// Lab 8 - Task 4: Maximum of N = 1000 integers with parallel reduction in shared memory.
// Pass 1: every block reduces its 256 values to one block maximum (tree reduction).
// Pass 2: one block reduces the block maxima to the final maximum, still on the GPU.
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cuda_runtime.h>

#define CHECK(call)                                                          \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            printf("CUDA error: %s (line %d)\\n", cudaGetErrorString(err),    \
                   __LINE__);                                                \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

#define N 1000
#define THREADS 256   // must be a power of two for the tree reduction

__global__ void maxReduce(const int *in, int *out, int n, bool report) {
    __shared__ int s[THREADS];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s[tid] = (i < n) ? in[i] : INT_MIN;          // spare threads hold INT_MIN (never the max)
    __syncthreads();

    // Tree reduction: 128, 64, ..., 1 -- each step halves the active threads
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) s[tid] = max(s[tid], s[tid + stride]);
        __syncthreads();                         // the whole step must finish before the next
    }
    if (tid == 0) {
        out[blockIdx.x] = s[0];
        if (report)
            printf("Block %d max = %d   Block %d, Thread %d\n", blockIdx.x, s[0], blockIdx.x, tid);
    }
}

int main() {
    int h_in[N];
    srand(42);
    for (int i = 0; i < N; i++) h_in[i] = rand() % 100000 - 50000;   // positive and negative

    int blocks = (N + THREADS - 1) / THREADS;    // 4 blocks
    int *d_in, *d_blockMax, *d_max;
    CHECK(cudaMalloc(&d_in, N * sizeof(int)));
    CHECK(cudaMalloc(&d_blockMax, blocks * sizeof(int)));
    CHECK(cudaMalloc(&d_max, sizeof(int)));
    CHECK(cudaMemcpy(d_in, h_in, N * sizeof(int), cudaMemcpyHostToDevice));

    printf("Pass 1: %d blocks x %d threads\n", blocks, THREADS);
    maxReduce<<<blocks, THREADS>>>(d_in, d_blockMax, N, true);
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    printf("Pass 2: 1 block reduces the %d block maxima\n", blocks);
    maxReduce<<<1, THREADS>>>(d_blockMax, d_max, blocks, false);
    CHECK(cudaGetLastError());

    int gpuMax;
    CHECK(cudaMemcpy(&gpuMax, d_max, sizeof(int), cudaMemcpyDeviceToHost));

    int cpuMax = INT_MIN, cpuIdx = -1;
    for (int i = 0; i < N; i++) if (h_in[i] > cpuMax) { cpuMax = h_in[i]; cpuIdx = i; }
    printf("\nGPU maximum = %d\nCPU maximum = %d (index %d)\nVerification: %s\n", gpuMax,
           cpuMax, cpuIdx, gpuMax == cpuMax ? "PASSED" : "FAILED");

    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_blockMax)); CHECK(cudaFree(d_max));
    return 0;
}
