#include <stdio.h>
#include <cuda_runtime.h>
int main(){ int count=0; cudaError_t err = cudaGetDeviceCount(&count); printf("Device count: %d, Error code: %d, Msg: %s\n", count, err, cudaGetErrorString(err)); return 0; }
