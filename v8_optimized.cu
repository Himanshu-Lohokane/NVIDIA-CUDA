#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <windows.h>

LARGE_INTEGER g_freq;
void init_timer() { QueryPerformanceFrequency(&g_freq); }
LARGE_INTEGER get_time() { LARGE_INTEGER t; QueryPerformanceCounter(&t); return t; }
double get_time_diff(LARGE_INTEGER s, LARGE_INTEGER e) {
    return (double)(e.QuadPart - s.QuadPart) / g_freq.QuadPart;
}

#define INPUT_SIZE  784
#define HIDDEN_SIZE 1024
#define OUTPUT_SIZE 10
#define TRAIN_SIZE  10000
#define BATCH_SIZE  32
#define EPOCHS      10
#define LEARNING_RATE 0.01f

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d  %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t st = (call); \
    if (st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %s:%d  %d\n", __FILE__, __LINE__, (int)st); \
        exit(1); \
    } \
} while(0)

/* -----------------------------------------------------------------------
   Network struct — stripped of dead fields (fp16 buffers, cuda graph)
   ----------------------------------------------------------------------- */
typedef struct {
    float *w1, *w2, *b1, *b2;          // parameters
    float *gw1, *gw2, *gb1, *gb2;      // gradients
    float *fc1, *fc2;                   // activations
    float *gh, *go;                     // gradient buffers
    float *loss;                        // per-sample loss
    float *loss_accum;                  // epoch loss accumulator (GPU)
    float *x[2];  int *y[2];           // double-buffered inputs
    cublasHandle_t h;
    cudaStream_t   s_transfer, s_compute;
    cudaEvent_t    e_sync;
} Net;

/* -----------------------------------------------------------------------
   Kernel 1: fused bias + ReLU  —  hidden layer only
   ----------------------------------------------------------------------- */
__global__ void __launch_bounds__(256)
fused_bias_relu(float *out, const float *b, int n, int sz)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * sz)
        out[i] = fmaxf(out[i] + b[i % sz], 0.f);
}

/* -----------------------------------------------------------------------
   Kernel 2: bias add — output layer only (NO ReLU before softmax!)
   ----------------------------------------------------------------------- */
__global__ void __launch_bounds__(256)
add_bias(float *out, const float *b, int n, int sz)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * sz)
        out[i] += b[i % sz];
}

/* -----------------------------------------------------------------------
   Kernel 3: softmax + cross-entropy loss, one block per sample.
   BUG FIX: proper block-wide reduction (not just one warp).
   Launch with exactly 32 threads — one warp per sample — which is plenty
   for OUTPUT_SIZE=10 and avoids the multi-warp __syncthreads issue.
   ----------------------------------------------------------------------- */
__global__ void
softmax_loss(float *o, const int *l, float *loss, int n)
{
    int b = blockIdx.x;
    if (b >= n) return;

    float *p = o + b * OUTPUT_SIZE;

    /* ---- max reduction (warp, 32 threads, OUTPUT_SIZE=10) ---- */
    float mx = -FLT_MAX;
    for (int i = threadIdx.x; i < OUTPUT_SIZE; i += blockDim.x)
        mx = fmaxf(mx, p[i]);
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    mx = __shfl_sync(0xffffffffu, mx, 0);           // broadcast to all lanes

    /* ---- exp and sum ---- */
    float su = 0.f;
    for (int i = threadIdx.x; i < OUTPUT_SIZE; i += blockDim.x) {
        p[i] = expf(p[i] - mx);
        su  += p[i];
    }
    for (int off = 16; off > 0; off >>= 1)
        su += __shfl_down_sync(0xffffffffu, su, off);
    su = __shfl_sync(0xffffffffu, su, 0);

    /* ---- normalise ---- */
    for (int i = threadIdx.x; i < OUTPUT_SIZE; i += blockDim.x)
        p[i] /= (su + 1e-7f);

    /* ---- loss — only lane 0 writes ---- */
    if (threadIdx.x == 0)
        loss[b] = -logf(fmaxf(p[l[b]], 1e-7f));
}

/* -----------------------------------------------------------------------
   Kernel 4: accumulate batch mean loss into a running epoch total.
   BUG FIX: accumulate *mean* (sum/BATCH_SIZE) so the epoch printout
   is already the per-batch average; divide by nb outside.
   Launch: 1 block, 32 threads (one warp, BATCH_SIZE=32).
   ----------------------------------------------------------------------- */
__global__ void
accum_loss(const float *l, float *a, int n)
{
    int i = threadIdx.x;
    float v = (i < n) ? l[i] : 0.f;
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    if (i == 0)
        atomicAdd(a, v / n);   // running sum of per-batch means
}

/* -----------------------------------------------------------------------
   Kernel 5: output gradient  d_loss/d_logit = (softmax - one_hot) / n
   ----------------------------------------------------------------------- */
__global__ void __launch_bounds__(256)
out_grad(float *g, const float *o, const int *l, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * OUTPUT_SIZE) return;
    int b = i / OUTPUT_SIZE, j = i % OUTPUT_SIZE;
    g[i] = (o[i] - (j == l[b] ? 1.f : 0.f)) / n;
}

/* -----------------------------------------------------------------------
   Kernel 6: ReLU backward
   ----------------------------------------------------------------------- */
__global__ void __launch_bounds__(256)
relu_back(float *g, const float *x, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = (x[i] > 0.f) ? g[i] : 0.f;
}

/* -----------------------------------------------------------------------
   Kernel 7: bias gradient — sum over batch dimension
   ----------------------------------------------------------------------- */
__global__ void __launch_bounds__(256)
bias_back(float *gb, const float *g, int n, int sz)
{
    extern __shared__ float sh[];
    int i = blockIdx.x;
    if (i >= sz) return;

    float s = 0.f;
    for (int b = threadIdx.x; b < n; b += blockDim.x)
        s += g[b * sz + i];
    sh[threadIdx.x] = s;
    __syncthreads();

    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) gb[i] = sh[0];
}

/* -----------------------------------------------------------------------
   Kernel 8: vectorised float4 weight update
   BUG FIX: biases that aren't multiples of 4 (OUTPUT_SIZE=10) are handled
   by a scalar fallback kernel below.
   ----------------------------------------------------------------------- */
__global__ void __launch_bounds__(256)
wupdate_vec(float4 *w, const float4 *g, int n4)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 wv = w[i], gv = g[i];
    wv.x -= LEARNING_RATE * gv.x;
    wv.y -= LEARNING_RATE * gv.y;
    wv.z -= LEARNING_RATE * gv.z;
    wv.w -= LEARNING_RATE * gv.w;
    w[i] = wv;
}

/* -----------------------------------------------------------------------
   Kernel 9: scalar weight update — for buffers whose size % 4 != 0
   (b2 and gb2 are size 10; wupdate_vec would skip elements 8 and 9)
   ----------------------------------------------------------------------- */
__global__ void __launch_bounds__(256)
wupdate_scalar(float *w, const float *g, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] -= LEARNING_RATE * g[i];
}

/* -----------------------------------------------------------------------
   init_net
   ----------------------------------------------------------------------- */
void init_net(Net *n)
{
    /* Parameters */
    CUDA_CHECK(cudaMalloc(&n->w1,  INPUT_SIZE  * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->w2,  HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->b1,  HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->b2,  OUTPUT_SIZE * sizeof(float)));
    /* Gradients */
    CUDA_CHECK(cudaMalloc(&n->gw1, INPUT_SIZE  * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->gw2, HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->gb1, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->gb2, OUTPUT_SIZE * sizeof(float)));
    /* Activations & temporaries */
    CUDA_CHECK(cudaMalloc(&n->fc1, BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->fc2, BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->gh,  BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->go,  BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->loss, BATCH_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->loss_accum, sizeof(float)));
    /* Double-buffered inputs */
    CUDA_CHECK(cudaMalloc(&n->x[0], BATCH_SIZE * INPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->x[1], BATCH_SIZE * INPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&n->y[0], BATCH_SIZE * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&n->y[1], BATCH_SIZE * sizeof(int)));

    /* cuBLAS */
    CUBLAS_CHECK(cublasCreate(&n->h));
    CUBLAS_CHECK(cublasSetMathMode(n->h, CUBLAS_TF32_TENSOR_OP_MATH));

    /* Streams & events */
    CUDA_CHECK(cudaStreamCreate(&n->s_transfer));
    CUDA_CHECK(cudaStreamCreate(&n->s_compute));
    CUDA_CHECK(cudaEventCreate(&n->e_sync));
    CUBLAS_CHECK(cublasSetStream(n->h, n->s_compute));

    /* He init on host, copy to device */
    float *w1 = (float*)malloc(INPUT_SIZE  * HIDDEN_SIZE * sizeof(float));
    float *w2 = (float*)malloc(HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float));
    float *b1 = (float*)calloc(HIDDEN_SIZE, sizeof(float));
    float *b2 = (float*)calloc(OUTPUT_SIZE, sizeof(float));

    float s1 = sqrtf(2.f / INPUT_SIZE),  s2 = sqrtf(2.f / HIDDEN_SIZE);
    for (int i = 0; i < INPUT_SIZE  * HIDDEN_SIZE; i++)
        w1[i] = ((float)rand() / RAND_MAX) * 2.f * s1 - s1;
    for (int i = 0; i < HIDDEN_SIZE * OUTPUT_SIZE; i++)
        w2[i] = ((float)rand() / RAND_MAX) * 2.f * s2 - s2;

    CUDA_CHECK(cudaMemcpy(n->w1, w1, INPUT_SIZE  * HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(n->w2, w2, HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(n->b1, b1, HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(n->b2, b2, OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));

    free(w1); free(w2); free(b1); free(b2);
}

/* -----------------------------------------------------------------------
   main
   ----------------------------------------------------------------------- */
int main(void)
{
    init_timer();
    srand(42);

    /* Pinned host buffers */
    float *xtr;
    int   *ytr;
    CUDA_CHECK(cudaHostAlloc(&xtr, TRAIN_SIZE * INPUT_SIZE * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&ytr, TRAIN_SIZE * sizeof(int),                cudaHostAllocDefault));

    /* Load data */
    FILE *f;
    f = fopen("./data/X_train.bin", "rb");
    if (!f) { fprintf(stderr, "Cannot open X_train.bin\n"); return 1; }
    fread(xtr, sizeof(float), TRAIN_SIZE * INPUT_SIZE, f);
    fclose(f);

    /* Normalise: (x - mean) / std   (MNIST: 0.1307, 0.3081) */
    const float mu = 0.1307f, sigma = 0.3081f;
    for (int i = 0; i < TRAIN_SIZE * INPUT_SIZE; i++)
        xtr[i] = (xtr[i] - mu) / sigma;

    f = fopen("./data/y_train.bin", "rb");
    if (!f) { fprintf(stderr, "Cannot open y_train.bin\n"); return 1; }
    fread(ytr, sizeof(int), TRAIN_SIZE, f);
    fclose(f);

    Net nn;
    init_net(&nn);

    const int nb = TRAIN_SIZE / BATCH_SIZE;
    LARGE_INTEGER t0 = get_time();

    /* Pre-load first batch */
    int cb = 0;
    CUDA_CHECK(cudaMemcpyAsync(nn.x[cb], xtr,
        BATCH_SIZE * INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice, nn.s_transfer));
    CUDA_CHECK(cudaMemcpyAsync(nn.y[cb], ytr,
        BATCH_SIZE * sizeof(int), cudaMemcpyHostToDevice, nn.s_transfer));

    for (int ep = 0; ep < EPOCHS; ep++) {

        /* Zero epoch loss accumulator */
        float h_zero = 0.f;
        CUDA_CHECK(cudaMemcpy(nn.loss_accum, &h_zero, sizeof(float), cudaMemcpyHostToDevice));

        for (int b = 0; b < nb; b++) {

            int nb2 = 1 - cb;

            /* Signal: transfer stream done → compute stream can proceed */
            CUDA_CHECK(cudaEventRecord(nn.e_sync, nn.s_transfer));
            CUDA_CHECK(cudaStreamWaitEvent(nn.s_compute, nn.e_sync, 0));

            /* Prefetch next batch on transfer stream while compute runs */
            if (b < nb - 1) {
                float *nx = xtr + ((b + 1) % nb) * BATCH_SIZE * INPUT_SIZE;
                int   *ny = ytr + ((b + 1) % nb) * BATCH_SIZE;
                CUDA_CHECK(cudaMemcpyAsync(nn.x[nb2], nx,
                    BATCH_SIZE * INPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice, nn.s_transfer));
                CUDA_CHECK(cudaMemcpyAsync(nn.y[nb2], ny,
                    BATCH_SIZE * sizeof(int), cudaMemcpyHostToDevice, nn.s_transfer));
            }

            /* ----------------------------------------------------------
               FORWARD PASS
               ---------------------------------------------------------- */
            float alpha = 1.f, beta = 0.f;

            /* fc1 = W1 * x  [HIDDEN x BATCH] */
            CUBLAS_CHECK(cublasSgemm(nn.h,
                CUBLAS_OP_N, CUBLAS_OP_N,
                HIDDEN_SIZE, BATCH_SIZE, INPUT_SIZE,
                &alpha, nn.w1, HIDDEN_SIZE,
                        nn.x[cb], INPUT_SIZE,
                &beta,  nn.fc1, HIDDEN_SIZE));

            /* fc1 += b1, then ReLU */
            fused_bias_relu<<<(BATCH_SIZE * HIDDEN_SIZE + 255) / 256, 256,
                              0, nn.s_compute>>>(
                nn.fc1, nn.b1, BATCH_SIZE, HIDDEN_SIZE);

            /* fc2 = W2 * fc1  [OUTPUT x BATCH] */
            CUBLAS_CHECK(cublasSgemm(nn.h,
                CUBLAS_OP_N, CUBLAS_OP_N,
                OUTPUT_SIZE, BATCH_SIZE, HIDDEN_SIZE,
                &alpha, nn.w2, OUTPUT_SIZE,
                        nn.fc1, HIDDEN_SIZE,
                &beta,  nn.fc2, OUTPUT_SIZE));

            /* fc2 += b2  (NO ReLU — these are logits for softmax!) */
            add_bias<<<(BATCH_SIZE * OUTPUT_SIZE + 255) / 256, 256,
                       0, nn.s_compute>>>(
                nn.fc2, nn.b2, BATCH_SIZE, OUTPUT_SIZE);

            /* ----------------------------------------------------------
               LOSS
               Softmax_loss launches one block per sample, 32 threads each
               (one warp: sufficient for OUTPUT_SIZE=10, avoids syncthreads).
               ---------------------------------------------------------- */
            softmax_loss<<<BATCH_SIZE, 32, 0, nn.s_compute>>>(
                nn.fc2, nn.y[cb], nn.loss, BATCH_SIZE);

            accum_loss<<<1, 32, 0, nn.s_compute>>>(
                nn.loss, nn.loss_accum, BATCH_SIZE);

            /* ----------------------------------------------------------
               BACKWARD PASS
               ---------------------------------------------------------- */
            /* dL/d_logit = (softmax_out - one_hot) / N */
            out_grad<<<(BATCH_SIZE * OUTPUT_SIZE + 255) / 256, 256,
                       0, nn.s_compute>>>(
                nn.go, nn.fc2, nn.y[cb], BATCH_SIZE);

            /* gw2 = go * fc1^T */
            CUBLAS_CHECK(cublasSgemm(nn.h,
                CUBLAS_OP_N, CUBLAS_OP_T,
                OUTPUT_SIZE, HIDDEN_SIZE, BATCH_SIZE,
                &alpha, nn.go,  OUTPUT_SIZE,
                        nn.fc1, HIDDEN_SIZE,
                &beta,  nn.gw2, OUTPUT_SIZE));

            /* gb2 = sum_batch(go) */
            bias_back<<<OUTPUT_SIZE, 256, 256 * sizeof(float), nn.s_compute>>>(
                nn.gb2, nn.go, BATCH_SIZE, OUTPUT_SIZE);

            /* gh = W2^T * go */
            CUBLAS_CHECK(cublasSgemm(nn.h,
                CUBLAS_OP_T, CUBLAS_OP_N,
                HIDDEN_SIZE, BATCH_SIZE, OUTPUT_SIZE,
                &alpha, nn.w2, OUTPUT_SIZE,
                        nn.go, OUTPUT_SIZE,
                &beta,  nn.gh, HIDDEN_SIZE));

            /* ReLU backward */
            relu_back<<<(BATCH_SIZE * HIDDEN_SIZE + 255) / 256, 256,
                        0, nn.s_compute>>>(
                nn.gh, nn.fc1, BATCH_SIZE * HIDDEN_SIZE);

            /* gw1 = gh * x^T */
            CUBLAS_CHECK(cublasSgemm(nn.h,
                CUBLAS_OP_N, CUBLAS_OP_T,
                HIDDEN_SIZE, INPUT_SIZE, BATCH_SIZE,
                &alpha, nn.gh,   HIDDEN_SIZE,
                        nn.x[cb], INPUT_SIZE,
                &beta,  nn.gw1, HIDDEN_SIZE));

            /* gb1 = sum_batch(gh) */
            bias_back<<<HIDDEN_SIZE, 256, 256 * sizeof(float), nn.s_compute>>>(
                nn.gb1, nn.gh, BATCH_SIZE, HIDDEN_SIZE);

            /* ----------------------------------------------------------
               WEIGHT UPDATE
               W1, b1 sizes are multiples of 4 → float4 path.
               W2 (HIDDEN*OUTPUT = 10240, ÷4 = 2560) → float4 path.
               b2 is size 10  → scalar path to avoid writing past buffer!
               ---------------------------------------------------------- */
            wupdate_vec<<<(INPUT_SIZE * HIDDEN_SIZE / 4 + 255) / 256, 256,
                          0, nn.s_compute>>>(
                (float4*)nn.w1, (float4*)nn.gw1, INPUT_SIZE * HIDDEN_SIZE / 4);

            wupdate_vec<<<(HIDDEN_SIZE * OUTPUT_SIZE / 4 + 255) / 256, 256,
                          0, nn.s_compute>>>(
                (float4*)nn.w2, (float4*)nn.gw2, HIDDEN_SIZE * OUTPUT_SIZE / 4);

            wupdate_vec<<<(HIDDEN_SIZE / 4 + 255) / 256, 256,
                          0, nn.s_compute>>>(
                (float4*)nn.b1, (float4*)nn.gb1, HIDDEN_SIZE / 4);

            /* b2: OUTPUT_SIZE=10, not a multiple of 4 — use scalar kernel */
            wupdate_scalar<<<1, OUTPUT_SIZE, 0, nn.s_compute>>>(
                nn.b2, nn.gb2, OUTPUT_SIZE);

            cb = nb2;
        }

        CUDA_CHECK(cudaDeviceSynchronize());

        float h_loss;
        CUDA_CHECK(cudaMemcpy(&h_loss, nn.loss_accum, sizeof(float), cudaMemcpyDeviceToHost));
        /* h_loss is sum of per-batch means; divide by nb for epoch mean */
        printf("Epoch %2d  loss: %.4f\n", ep, h_loss / nb);
    }

    LARGE_INTEGER t1 = get_time();
    printf("\nTotal training time: %.3f s\n", get_time_diff(t0, t1));

    printf("\n=== V9: BUG-FIXED + ALL SAFE OPTIMISATIONS ===\n");
    printf("  [FIX] Removed ReLU on output logits (was corrupting softmax)\n");
    printf("  [FIX] softmax_loss uses 32-thread warp — correct reduction\n");
    printf("  [FIX] b2 update uses scalar kernel (OUTPUT_SIZE=10 not div by 4)\n");
    printf("  [FIX] Epoch loss correctly divided by nb\n");
    printf("  [REM] Removed dead FP16 buffers and CUDA Graph stubs\n");
    printf("  [ OK] GPU-side loss accumulation (no per-batch D2H)\n");
    printf("  [ OK] float4 vectorised weight updates (W1, W2, b1)\n");
    printf("  [ OK] Async double-buffered H2D prefetch\n");
    printf("  [ OK] cudaStreamWaitEvent compute/transfer overlap\n");
    printf("  [ OK] TF32 Tensor Cores via cuBLAS\n");
    printf("  [ OK] Pinned host memory\n");
    printf("  [ OK] Fused bias+ReLU kernel (hidden layer)\n");
    printf("  [ OK] Shared-memory bias backward\n");
    printf("  [ OK] All kernels bound to s_compute stream\n");

    /* Cleanup */
    cudaFree(nn.w1);  cudaFree(nn.w2);  cudaFree(nn.b1);  cudaFree(nn.b2);
    cudaFree(nn.gw1); cudaFree(nn.gw2); cudaFree(nn.gb1); cudaFree(nn.gb2);
    cudaFree(nn.fc1); cudaFree(nn.fc2); cudaFree(nn.gh);  cudaFree(nn.go);
    cudaFree(nn.loss); cudaFree(nn.loss_accum);
    cudaFree(nn.x[0]); cudaFree(nn.x[1]);
    cudaFree(nn.y[0]); cudaFree(nn.y[1]);
    cublasDestroy(nn.h);
    cudaStreamDestroy(nn.s_transfer);
    cudaStreamDestroy(nn.s_compute);
    cudaEventDestroy(nn.e_sync);
    cudaFreeHost(xtr);
    cudaFreeHost(ytr);

    return 0;
}
