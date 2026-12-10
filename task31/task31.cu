// Lab 11 - Task 2: Maximum of 5,000,000 random integers (positive and negative) using atomicMax
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cuda_runtime.h>

#define CHECK(call)                                                          \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            printf("CUDA error: %s (line %d)\n", cudaGetErrorString(err),    \
                   __LINE__);                                                \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

// KERNEL: each thread reads its value and offers it to max_val.
// atomicMax compares and (if bigger) writes in one uninterruptible step.
__global__ void atomicMaxKernel(const int *data, int *max_val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int my_value = data[i];
        atomicMax(max_val, my_value);
    }
}

int main() {
    const int N = 5000000;
    const size_t bytes = (size_t)N * sizeof(int);

    // 1. 5 million random integers, roughly -1,073,741,823 ... +1,073,741,823
    int *h_data = (int *)malloc(bytes);
    srand(42);
    for (int i = 0; i < N; i++) h_data[i] = rand() - RAND_MAX / 2;

    int negatives = 0;
    for (int i = 0; i < N; i++) if (h_data[i] < 0) negatives++;

    // 2. Device memory for the data and for the single variable max_val
    int *d_data, *d_max;
    CHECK(cudaMalloc(&d_data, bytes));
    CHECK(cudaMalloc(&d_max, sizeof(int)));
    CHECK(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice));

    // 3. Initialize max_val to INT_MIN by COPYING it from the host.
    //    (cudaMemset can't do this: it sets every BYTE to the same value,
    //     and INT_MIN = 0x80000000 has different bytes.)
    int h_max = INT_MIN;
    CHECK(cudaMemcpy(d_max, &h_max, sizeof(int), cudaMemcpyHostToDevice));

    // 4. Launch, time with cudaEvent, wait
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    CHECK(cudaEventRecord(start));
    atomicMaxKernel<<<blocks, threads>>>(d_data, d_max, N);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaGetLastError());
    float ms = 0.0f;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 5. Copy the single result back
    CHECK(cudaMemcpy(&h_max, d_max, sizeof(int), cudaMemcpyDeviceToHost));

    // 6. CPU check
    int cpuMax = INT_MIN, cpuIdx = -1, cpuMin = INT_MAX;
    for (int i = 0; i < N; i++) {
        if (h_data[i] > cpuMax) { cpuMax = h_data[i]; cpuIdx = i; }
        if (h_data[i] < cpuMin) cpuMin = h_data[i];
    }

    printf("N = %d integers (%d negative, %d non-negative), range %d to %d\n", N, negatives,
           N - negatives, cpuMin, cpuMax);
    printf("Launch: %d blocks x %d threads, kernel time %.3f ms\n\n", blocks, threads, ms);
    printf("GPU maximum (atomicMax) = %d\n", h_max);
    printf("CPU maximum             = %d (at index %d)\n", cpuMax, cpuIdx);
    printf("Verification: %s\n", h_max == cpuMax ? "PASSED" : "FAILED");

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(d_data));
    CHECK(cudaFree(d_max));
    free(h_data);
    return 0;
}
