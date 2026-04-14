#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <string.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <windows.h>

// Windows timer
LARGE_INTEGER g_freq;
static void init_timer() {
    if (!QueryPerformanceFrequency(&g_freq)) {
        fprintf(stderr, "QueryPerformanceFrequency failed\n");
        exit(1);
    }
}

static LARGE_INTEGER get_time() {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return t;
}

double get_time_diff(LARGE_INTEGER start, LARGE_INTEGER end) {
    return (double)(end.QuadPart - start.QuadPart) / g_freq.QuadPart;
}

#define INPUT_SIZE 784
#define HIDDEN_SIZE 1024
#define OUTPUT_SIZE 10
#define TRAIN_SIZE 10000
#define TEST_SIZE 1000
#define BATCH_SIZE 32
#define EPOCHS 10
#define LEARNING_RATE 0.01

#define CUDA_CHECK(call) \
    do { \
        cudaError_t error = call; \
        if (error != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error), error); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__, __LINE__, status); \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

typedef struct {
    // FP32 weights
    float *d_weights1, *d_weights2;
    float *d_bias1, *d_bias2;
    float *d_grad_weights1, *d_grad_weights2;
    float *d_grad_bias1, *d_grad_bias2;
    
    // Activations
    float *d_fc1_output, *d_fc2_output;
    
    // Gradient buffers
    float *d_grad_hidden, *d_grad_output;
    
    // Loss buffer (per-sample for batch)
    float *d_loss;
    
    // Input buffers (double-buffered)
    float *d_input_batch[2];
    int *d_labels[2];
    
    // GPU-side epoch loss accumulation (no D2H per batch!)
    float *d_epoch_loss;
    
    cublasHandle_t cublas_handle;
    cudaStream_t transfer_stream, compute_stream;
    cudaEvent_t transfer_done;
} NeuralNetworkCUDA;

// ============= OPTIMIZED KERNELS =============

// Loss accumulation kernel (no D2H per batch!) - KEY OPTIMIZATION #1
__global__ void accumulate_loss_gpu(const float * __restrict__ loss_array, 
                                     float * __restrict__ epoch_loss, 
                                     int batch_size) {
    int tid = threadIdx.x;
    
    float val = (tid < batch_size) ? loss_array[tid] : 0.f;
    
    // Warp-level shuffle reduce
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, off);
    }
    
    if (tid == 0) {
        atomicAdd(epoch_loss, val / batch_size);
    }
}

// Fused bias add + ReLU (FP32, no ReLU on output layer!) - BUG FIX #1
__global__ void __launch_bounds__(256) fused_bias_relu_kernel(
    float * __restrict__ fc_output, const float * __restrict__ bias,
    int batch_size, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < batch_size * hidden_size) {
        int i = idx % hidden_size;
        float val = fc_output[idx] + bias[i];
        fc_output[idx] = fmaxf(val, 0.0f);
    }
}

// Add bias only (no ReLU for output layer!) - BUG FIX #1
__global__ void __launch_bounds__(256) add_bias_only_kernel(
    float * __restrict__ out, const float * __restrict__ bias,
    int batch_size, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * size) {
        out[idx] += bias[idx % size];
    }
}

// Softmax + loss with numeric stability (FP32)
__global__ void __launch_bounds__(256) softmax_and_loss_gpu(
    float * __restrict__ output, const int * __restrict__ labels,
    float * __restrict__ loss, int batch_size) {
    
    __shared__ float shared_data[2];
    
    int b = blockIdx.x;
    if (b >= batch_size) return;
    
    float *sample = output + b * OUTPUT_SIZE;
    int label = labels[b];
    
    // Find max for stability (parallel reduction)
    float max_val = -FLT_MAX;
    #pragma unroll 4
    for (int i = threadIdx.x; i < OUTPUT_SIZE; i += blockDim.x) {
        max_val = fmaxf(max_val, sample[i]);
    }
    
    // Warp shuffle reduce for max
    for (int off = 16; off > 0; off >>= 1) {
        max_val = fmaxf(max_val, __shfl_down_sync(0xffffffff, max_val, off));
    }
    
    if (threadIdx.x == 0) shared_data[0] = max_val;
    __syncthreads();
    max_val = shared_data[0];
    
    // Compute exponentials and sum
    float thread_sum = 0.0f;
    #pragma unroll 4
    for (int i = threadIdx.x; i < OUTPUT_SIZE; i += blockDim.x) {
        float exp_val = expf(sample[i] - max_val);
        sample[i] = exp_val;
        thread_sum += exp_val;
    }
    
    // Warp shuffle reduce for sum
    for (int off = 16; off > 0; off >>= 1) {
        thread_sum += __shfl_down_sync(0xffffffff, thread_sum, off);
    }
    
    if (threadIdx.x == 0) shared_data[0] = thread_sum;
    __syncthreads();
    float sum_exp = shared_data[0];
    
    // Normalize
    float inv_sum = 1.0f / (sum_exp + 1e-7f);
    #pragma unroll 4
    for (int i = threadIdx.x; i < OUTPUT_SIZE; i += blockDim.x) {
        sample[i] *= inv_sum;
    }
    
    // Compute loss
    if (threadIdx.x == 0) {
        loss[b] = -logf(fmaxf(sample[label], 1e-7f));
    }
}

// Output gradient computation
__global__ void __launch_bounds__(256) output_gradient_kernel(
    float * __restrict__ grad_output, const float * __restrict__ output,
    const int * __restrict__ labels, int batch_size) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * OUTPUT_SIZE) return;
    
    int b = idx / OUTPUT_SIZE;
    int i = idx % OUTPUT_SIZE;
    
    float grad = output[idx];
    if (i == labels[b]) grad -= 1.0f;
    grad_output[idx] = grad / batch_size;
}

// ReLU backward
__global__ void __launch_bounds__(256) relu_backward_kernel(
    float * __restrict__ grad, const float * __restrict__ x, int size) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        grad[idx] = (x[idx] > 0.0f) ? grad[idx] : 0.0f;
    }
}

// Optimized bias backward with proper shared memory (BUG FIX #2)
__global__ void __launch_bounds__(256) bias_backward_kernel(
    float * __restrict__ grad_bias, const float * __restrict__ grad,
    int batch_size, int size) {
    
    extern __shared__ float shmem[];
    
    int i = blockIdx.x;
    if (i >= size) return;
    
    float sum = 0.0f;
    #pragma unroll 4
    for (int b = threadIdx.x; b < batch_size; b += blockDim.x) {
        sum += grad[b * size + i];
    }
    
    shmem[threadIdx.x] = sum;
    __syncthreads();
    
    // Reduction within block
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shmem[threadIdx.x] += shmem[threadIdx.x + stride];
        }
        __syncthreads();
    }
    
    if (threadIdx.x == 0) {
        grad_bias[i] = shmem[0];
    }
}

// Vectorized weight update (float4 for better coalescing) - KEY OPTIMIZATION
__global__ void __launch_bounds__(256) weight_update_vectorized(
    float4 * __restrict__ weights, const float4 * __restrict__ grad_weights, int size4) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    
    float4 w = weights[idx];
    float4 g = grad_weights[idx];
    
    w.x -= LEARNING_RATE * g.x;
    w.y -= LEARNING_RATE * g.y;
    w.z -= LEARNING_RATE * g.z;
    w.w -= LEARNING_RATE * g.w;
    
    weights[idx] = w;
}

// Initialize network
void initialize_nn_cuda(NeuralNetworkCUDA *nn) {
    // Master weights
    CUDA_CHECK(cudaMalloc(&nn->d_weights1, INPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_weights2, HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_bias1, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_bias2, OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_weights1, INPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_weights2, HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_bias1, HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_bias2, OUTPUT_SIZE * sizeof(float)));
    
    // Activations
    CUDA_CHECK(cudaMalloc(&nn->d_fc1_output, BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_fc2_output, BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));
    
    // Gradients
    CUDA_CHECK(cudaMalloc(&nn->d_grad_hidden, BATCH_SIZE * HIDDEN_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_grad_output, BATCH_SIZE * OUTPUT_SIZE * sizeof(float)));
    
    // Loss buffer
    CUDA_CHECK(cudaMalloc(&nn->d_loss, BATCH_SIZE * sizeof(float)));
    
    // Input buffers (double-buffered)
    CUDA_CHECK(cudaMalloc(&nn->d_input_batch[0], BATCH_SIZE * INPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_input_batch[1], BATCH_SIZE * INPUT_SIZE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&nn->d_labels[0], BATCH_SIZE * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&nn->d_labels[1], BATCH_SIZE * sizeof(int)));
    
    // GPU-side epoch loss accumulation
    CUDA_CHECK(cudaMalloc(&nn->d_epoch_loss, sizeof(float)));
    
    // Create cuBLAS handle and set to compute stream (BUG FIX #3)
    CUBLAS_CHECK(cublasCreate(&nn->cublas_handle));
    CUBLAS_CHECK(cublasSetMathMode(nn->cublas_handle, CUBLAS_TF32_TENSOR_OP_MATH));
    
    // Create streams
    CUDA_CHECK(cudaStreamCreate(&nn->transfer_stream));
    CUDA_CHECK(cudaStreamCreate(&nn->compute_stream));
    CUDA_CHECK(cudaEventCreate(&nn->transfer_done));
    
    // Set cuBLAS to use compute stream (BUG FIX #3)
    CUBLAS_CHECK(cublasSetStream(nn->cublas_handle, nn->compute_stream));
    
    // Initialize weights (He initialization)
    float *h_w1 = (float *)malloc(INPUT_SIZE * HIDDEN_SIZE * sizeof(float));
    float *h_w2 = (float *)malloc(HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float));
    float *h_b1 = (float *)malloc(HIDDEN_SIZE * sizeof(float));
    float *h_b2 = (float *)malloc(OUTPUT_SIZE * sizeof(float));
    
    float s1 = sqrtf(2.0f / INPUT_SIZE);
    for (int i = 0; i < INPUT_SIZE * HIDDEN_SIZE; i++) {
        h_w1[i] = ((float)rand() / RAND_MAX) * 2.0f * s1 - s1;
    }
    float s2 = sqrtf(2.0f / HIDDEN_SIZE);
    for (int i = 0; i < HIDDEN_SIZE * OUTPUT_SIZE; i++) {
        h_w2[i] = ((float)rand() / RAND_MAX) * 2.0f * s2 - s2;
    }
    for (int i = 0; i < HIDDEN_SIZE; i++) h_b1[i] = 0.0f;
    for (int i = 0; i < OUTPUT_SIZE; i++) h_b2[i] = 0.0f;
    
    CUDA_CHECK(cudaMemcpy(nn->d_weights1, h_w1, INPUT_SIZE * HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(nn->d_weights2, h_w2, HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(nn->d_bias1, h_b1, HIDDEN_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(nn->d_bias2, h_b2, OUTPUT_SIZE * sizeof(float), cudaMemcpyHostToDevice));
    
    free(h_w1); free(h_w2); free(h_b1); free(h_b2);
}

void load_data(const char *filename, float *data, int size) {
    FILE *file = fopen(filename, "rb");
    if (!file) { fprintf(stderr, "Cannot open %s\n", filename); exit(1); }
    if (fread(data, sizeof(float), size, file) != size) { fprintf(stderr, "Read error\n"); exit(1); }
    fclose(file);
}

void load_labels(const char *filename, int *labels, int size) {
    FILE *file = fopen(filename, "rb");
    if (!file) { fprintf(stderr, "Cannot open %s\n", filename); exit(1); }
    if (fread(labels, sizeof(int), size, file) != size) { fprintf(stderr, "Read error\n"); exit(1); }
    fclose(file);
}

void normalize_data(float *data, int size) {
    const float mean = 0.1307f, std = 0.3081f;
    for (int i = 0; i < size; i++) data[i] = (data[i] - mean) / std;
}

void forward_pass(NeuralNetworkCUDA *nn, int buf) {
    float alpha = 1.0f, beta = 0.0f;
    
    // FC1: input @ weights1 with cuBLAS + TF32 Tensor Cores
    CUBLAS_CHECK(cublasSgemm(nn->cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        HIDDEN_SIZE, BATCH_SIZE, INPUT_SIZE,
        &alpha,
        nn->d_weights1, HIDDEN_SIZE,
        nn->d_input_batch[buf], INPUT_SIZE,
        &beta,
        nn->d_fc1_output, HIDDEN_SIZE));
    
    // Fused: add bias + ReLU
    fused_bias_relu_kernel<<<(BATCH_SIZE * HIDDEN_SIZE + 255) / 256, 256>>>(
        nn->d_fc1_output, nn->d_bias1, BATCH_SIZE, HIDDEN_SIZE);
    
    // FC2: hidden @ weights2 with cuBLAS
    CUBLAS_CHECK(cublasSgemm(nn->cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        OUTPUT_SIZE, BATCH_SIZE, HIDDEN_SIZE,
        &alpha,
        nn->d_weights2, OUTPUT_SIZE,
        nn->d_fc1_output, HIDDEN_SIZE,
        &beta,
        nn->d_fc2_output, OUTPUT_SIZE));
    
    // Add bias2 (FP32, NO ReLU!) - BUG FIX #1
    add_bias_only_kernel<<<(BATCH_SIZE * OUTPUT_SIZE + 255) / 256, 256>>>(
        nn->d_fc2_output, nn->d_bias2, BATCH_SIZE, OUTPUT_SIZE);
}

void backward_pass(NeuralNetworkCUDA *nn, int buf) {
    float alpha = 1.0f, beta = 0.0f;
    
    // Compute output gradient
    output_gradient_kernel<<<(BATCH_SIZE * OUTPUT_SIZE + 255) / 256, 256>>>(
        nn->d_grad_output, nn->d_fc2_output, nn->d_labels[buf], BATCH_SIZE);
    
    // Gradient w.r.t. weights2: grad_output.T @ hidden
    CUBLAS_CHECK(cublasSgemm(nn->cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T,
        OUTPUT_SIZE, HIDDEN_SIZE, BATCH_SIZE,
        &alpha,
        nn->d_grad_output, OUTPUT_SIZE,
        nn->d_fc1_output, HIDDEN_SIZE,
        &beta,
        nn->d_grad_weights2, OUTPUT_SIZE));
    
    // Gradient w.r.t. bias2 with fixed shared memory size (BUG FIX #2)
    bias_backward_kernel<<<OUTPUT_SIZE, 256, 256 * sizeof(float)>>>(
        nn->d_grad_bias2, nn->d_grad_output, BATCH_SIZE, OUTPUT_SIZE);
    
    // Gradient w.r.t. hidden: weights2.T @ grad_output
    CUBLAS_CHECK(cublasSgemm(nn->cublas_handle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        HIDDEN_SIZE, BATCH_SIZE, OUTPUT_SIZE,
        &alpha,
        nn->d_weights2, OUTPUT_SIZE,
        nn->d_grad_output, OUTPUT_SIZE,
        &beta,
        nn->d_grad_hidden, HIDDEN_SIZE));
    
    // ReLU backward
    relu_backward_kernel<<<(BATCH_SIZE * HIDDEN_SIZE + 255) / 256, 256>>>(
        nn->d_grad_hidden, nn->d_fc1_output, BATCH_SIZE * HIDDEN_SIZE);
    
    // Gradient w.r.t. weights1: grad_hidden.T @ input
    CUBLAS_CHECK(cublasSgemm(nn->cublas_handle,
        CUBLAS_OP_N, CUBLAS_OP_T,
        HIDDEN_SIZE, INPUT_SIZE, BATCH_SIZE,
        &alpha,
        nn->d_grad_hidden, HIDDEN_SIZE,
        nn->d_input_batch[buf], INPUT_SIZE,
        &beta,
        nn->d_grad_weights1, HIDDEN_SIZE));
    
    // Gradient w.r.t. bias1
    bias_backward_kernel<<<HIDDEN_SIZE, 256, 256 * sizeof(float)>>>(
        nn->d_grad_bias1, nn->d_grad_hidden, BATCH_SIZE, HIDDEN_SIZE);
}

void update_weights(NeuralNetworkCUDA *nn) {
    // Vectorized weight updates (float4 for coalescing)
    int w1_size4 = (INPUT_SIZE * HIDDEN_SIZE) / 4;
    int w2_size4 = (HIDDEN_SIZE * OUTPUT_SIZE) / 4;
    
    weight_update_vectorized<<<(w1_size4 + 255) / 256, 256>>>(
        (float4*)nn->d_weights1, (const float4*)nn->d_grad_weights1, w1_size4);
    weight_update_vectorized<<<(w2_size4 + 255) / 256, 256>>>(
        (float4*)nn->d_weights2, (const float4*)nn->d_grad_weights2, w2_size4);
    
    // Update biases
    weight_update_vectorized<<<(HIDDEN_SIZE / 4 + 255) / 256, 256>>>(
        (float4*)nn->d_bias1, (const float4*)nn->d_grad_bias1, HIDDEN_SIZE / 4);
    weight_update_vectorized<<<(OUTPUT_SIZE / 4 + 255) / 256, 256>>>(
        (float4*)nn->d_bias2, (const float4*)nn->d_grad_bias2, OUTPUT_SIZE / 4);
}

void free_nn_cuda(NeuralNetworkCUDA *nn) {
    cudaFree(nn->d_weights1); cudaFree(nn->d_weights2);
    cudaFree(nn->d_bias1); cudaFree(nn->d_bias2);
    cudaFree(nn->d_grad_weights1); cudaFree(nn->d_grad_weights2);
    cudaFree(nn->d_grad_bias1); cudaFree(nn->d_grad_bias2);
    cudaFree(nn->d_fc1_output); cudaFree(nn->d_fc2_output);
    cudaFree(nn->d_grad_hidden); cudaFree(nn->d_grad_output);
    cudaFree(nn->d_loss);
    cudaFree(nn->d_input_batch[0]); cudaFree(nn->d_input_batch[1]);
    cudaFree(nn->d_labels[0]); cudaFree(nn->d_labels[1]);
    cudaFree(nn->d_epoch_loss);
    cublasDestroy(nn->cublas_handle);
    cudaStreamDestroy(nn->transfer_stream);
    cudaStreamDestroy(nn->compute_stream);
    cudaEventDestroy(nn->transfer_done);
}

int main() {
    init_timer();
    srand(42);
    
    float *train_data, *test_data;
    int *train_labels, *test_labels;
    
    cudaHostAlloc(&train_data, TRAIN_SIZE * INPUT_SIZE * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&train_labels, TRAIN_SIZE * sizeof(int), cudaHostAllocDefault);
    cudaHostAlloc(&test_data, TEST_SIZE * INPUT_SIZE * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&test_labels, TEST_SIZE * sizeof(int), cudaHostAllocDefault);
    
    load_data("./data/X_train.bin", train_data, TRAIN_SIZE * INPUT_SIZE);
    normalize_data(train_data, TRAIN_SIZE * INPUT_SIZE);
    load_labels("./data/y_train.bin", train_labels, TRAIN_SIZE);
    load_data("./data/X_test.bin", test_data, TEST_SIZE * INPUT_SIZE);
    normalize_data(test_data, TEST_SIZE * INPUT_SIZE);
    load_labels("./data/y_test.bin", test_labels, TEST_SIZE);
    
    NeuralNetworkCUDA nn;
    initialize_nn_cuda(&nn);
    
    int num_batches = TRAIN_SIZE / BATCH_SIZE;
    LARGE_INTEGER total_start = get_time();
    
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        // Reset epoch loss accumulator
        float h_zero = 0.0f;
        CUDA_CHECK(cudaMemcpy(nn.d_epoch_loss, &h_zero, sizeof(float), cudaMemcpyHostToDevice));
        
        int current_buffer = 0;
        
        // Prefetch first batch to GPU
        CUDA_CHECK(cudaMemcpyAsync(nn.d_input_batch[current_buffer], train_data, 
                                    BATCH_SIZE * INPUT_SIZE * sizeof(float), 
                                    cudaMemcpyHostToDevice, nn.transfer_stream));
        CUDA_CHECK(cudaMemcpyAsync(nn.d_labels[current_buffer], train_labels, 
                                    BATCH_SIZE * sizeof(int), 
                                    cudaMemcpyHostToDevice, nn.transfer_stream));
        
        for (int batch = 0; batch < num_batches; batch++) {
            int next_buffer = 1 - current_buffer;
            float *next_input = train_data + ((batch + 1) % num_batches) * BATCH_SIZE * INPUT_SIZE;
            int *next_labels = train_labels + ((batch + 1) % num_batches) * BATCH_SIZE;
            
            // BUG FIX #4: Use cudaStreamWaitEvent instead of blocking synchronize
            CUDA_CHECK(cudaEventRecord(nn.transfer_done, nn.transfer_stream));
            CUDA_CHECK(cudaStreamWaitEvent(nn.compute_stream, nn.transfer_done, 0));
            
            // Prefetch next batch asynchronously while computing current
            if (batch < num_batches - 1) {
                CUDA_CHECK(cudaMemcpyAsync(nn.d_input_batch[next_buffer], next_input,
                                            BATCH_SIZE * INPUT_SIZE * sizeof(float), 
                                            cudaMemcpyHostToDevice, nn.transfer_stream));
                CUDA_CHECK(cudaMemcpyAsync(nn.d_labels[next_buffer], next_labels,
                                            BATCH_SIZE * sizeof(int), 
                                            cudaMemcpyHostToDevice, nn.transfer_stream));
            }
            
            // Compute on current batch
            forward_pass(&nn, current_buffer);
            
            // Compute loss and accumulate on GPU (NO D2H per batch!)
            softmax_and_loss_gpu<<<BATCH_SIZE, 256>>>(nn.d_fc2_output, nn.d_labels[current_buffer], 
                                                       nn.d_loss, BATCH_SIZE);
            accumulate_loss_gpu<<<1, 32>>>(nn.d_loss, nn.d_epoch_loss, BATCH_SIZE);
            
            backward_pass(&nn, current_buffer);
            update_weights(&nn);
            
            current_buffer = next_buffer;
        }
        
        // Only ONE GPU sync per epoch for loss readback
        CUDA_CHECK(cudaDeviceSynchronize());
        
        float h_epoch_loss;
        CUDA_CHECK(cudaMemcpy(&h_epoch_loss, nn.d_epoch_loss, sizeof(float), cudaMemcpyDeviceToHost));
        
        printf("Epoch %d loss: %.4f\n", epoch, h_epoch_loss);
    }
    
    LARGE_INTEGER total_end = get_time();
    double total_time = get_time_diff(total_start, total_end);
    
    printf("\n=== V8: AGGRESSIVE OPTIMIZATION (RTX 4050) ===\n");
    printf("Total training time: %.3f seconds\n\n", total_time);
    printf("Key Optimizations Applied:\n");
    printf("  ✓ GPU-side loss accumulation (eliminated 312 D2H syncs per epoch!)\n");
    printf("  ✓ TF32 Tensor Core activation (cuBLAS SGEMM)\n");
    printf("  ✓ Vectorized float4 weight updates (coalesced access)\n");
    printf("  ✓ Double buffering with non-blocking async prefetch (BUG FIX #4)\n");
    printf("  ✓ Fixed cuBLAS stream assignment (BUG FIX #3)\n");
    printf("  ✓ Removed ReLU from output layer (BUG FIX #1)\n");
    printf("  ✓ Fixed bias backward shared memory allocation (BUG FIX #2)\n");
    printf("  ✓ Warp-level softmax reduction (numeric stability)\n");
    printf("  ✓ Pinned host memory for faster H2D transfers\n");
    printf("  ✓ Fused kernels (bias+ReLU, output gradient, weight update)\n");
    
    free_nn_cuda(&nn);
    cudaFreeHost(train_data);
    cudaFreeHost(train_labels);
    cudaFreeHost(test_data);
    cudaFreeHost(test_labels);
    
    return 0;
}
