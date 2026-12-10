// Lab 8 - Task 1: Add two arrays on the GPU, c[i] = a[i] + b[i], N = 1000.
// Like the hello example, the GPU prints sample results with the block and thread
// that computed them.
#include <cstdio>
#include <cstdlib>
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
#define THREADS 256

__global__ void addArrays(const int *a, const int *b, int *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index of this thread
    if (i < n) {                                     // the last block has spare threads
        c[i] = a[i] + b[i];
        if (i % 100 == 0 || i == n - 1)              // print a sample, not all 1000 lines
            printf("c[%3d] = %3d + %4d = %4d   Block %d, Thread %d\n", i, a[i], b[i], c[i],
                   blockIdx.x, threadIdx.x);
    }
}

int main() {
    int h_a[N], h_b[N], h_c[N];
    for (int i = 0; i < N; i++) { h_a[i] = i; h_b[i] = 2 * i; }   // any values

    int *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, N * sizeof(int)));
    CHECK(cudaMalloc(&d_b, N * sizeof(int)));
    CHECK(cudaMalloc(&d_c, N * sizeof(int)));
    CHECK(cudaMemcpy(d_a, h_a, N * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, N * sizeof(int), cudaMemcpyHostToDevice));

    int blocks = (N + THREADS - 1) / THREADS;                     // 4 blocks of 256 threads
    printf("Launching %d blocks x %d threads for N = %d\n\n", blocks, THREADS, N);
    addArrays<<<blocks, THREADS>>>(d_a, d_b, d_c, N);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(h_c, d_c, N * sizeof(int), cudaMemcpyDeviceToHost));   // waits for the kernel

    int errors = 0;
    for (int i = 0; i < N; i++) if (h_c[i] != h_a[i] + h_b[i]) errors++;
    printf("\nAll %d results checked on the CPU: %s\n", N, errors == 0 ? "PASSED" : "FAILED");

    CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
    return 0;
}
