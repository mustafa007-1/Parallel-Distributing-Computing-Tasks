// Lab 11 - Task 1: Sum of 10,000,000 random floats using atomicAdd on ONE global variable
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <cuda_runtime.h>

// Stops the program with a readable message if any CUDA call fails
#define CHECK(call)                                                          \
    do {                                                                     \
        cudaError_t err = (call);                                            \
        if (err != cudaSuccess) {                                            \
            printf("CUDA error: %s (line %d)\n", cudaGetErrorString(err),    \
                   __LINE__);                                                \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

#define THREADS 256
#define REPEAT 5      // timed runs, averaged

// KERNEL (the task): every thread adds its ONE element straight into total_sum.
// atomicAdd makes "read total_sum, add, write it back" one uninterruptible step,
// so no update is lost -- but all 10 million threads queue up on the same address.
__global__ void atomicSumKernel(const float *data, float *total_sum, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(total_sum, data[i]);
    }
}

// EXTRA (for comparison only): add up each block's 256 values in shared memory first,
// then ONE thread per block does atomicAdd -> 39,063 atomics instead of 10,000,000.
__global__ void blockSumKernel(const float *data, float *total_sum, int n) {
    __shared__ float s[THREADS];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s[tid] = (i < n) ? data[i] : 0.0f;          // threads past the end add 0
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) atomicAdd(total_sum, s[0]);
}

// Runs one of the two kernels REPEAT times; returns average kernel time (ms), stores the sum
float timeKernel(bool blockVersion, const float *d_data, float *d_sum, int n, float *result) {
    int blocks = (n + THREADS - 1) / THREADS;
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float totalMs = 0.0f;
    for (int r = 0; r <= REPEAT; r++) {                     // r = 0 is a warm-up run
        CHECK(cudaMemset(d_sum, 0, sizeof(float)));         // total_sum = 0.0f (all-zero bytes)
        CHECK(cudaEventRecord(start));
        if (blockVersion) blockSumKernel<<<blocks, THREADS>>>(d_data, d_sum, n);
        else              atomicSumKernel<<<blocks, THREADS>>>(d_data, d_sum, n);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaGetLastError());
        float ms = 0.0f;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (r > 0) totalMs += ms;
    }
    CHECK(cudaMemcpy(result, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return totalMs / REPEAT;
}

int main() {
    const int N = 10000000;
    const size_t bytes = (size_t)N * sizeof(float);

    // 1. 10 million random floats in [0, 1)  (fixed seed: same data every run)
    float *h_data = (float *)malloc(bytes);
    srand(42);
    for (int i = 0; i < N; i++) h_data[i] = rand() / (float)RAND_MAX;

    // 2. Device memory: the data, and the single global variable total_sum
    float *d_data, *d_sum;
    CHECK(cudaMalloc(&d_data, bytes));
    CHECK(cudaMalloc(&d_sum, sizeof(float)));
    CHECK(cudaMemcpy(d_data, h_data, bytes, cudaMemcpyHostToDevice));

    // 3. GPU: atomic version (the task) and block-reduced version (extra)
    float gpuAtomic = 0.0f, gpuBlock = 0.0f;
    float msAtomic = timeKernel(false, d_data, d_sum, N, &gpuAtomic);
    float msBlock  = timeKernel(true,  d_data, d_sum, N, &gpuBlock);

    // 4. CPU: sequential float loop (bonus comparison) + double loop (accurate reference)
    float cpuFloat = 0.0f;
    double cpuMsTotal = 0.0;
    for (int r = 0; r < REPEAT; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        float s = 0.0f;
        for (int i = 0; i < N; i++) s += h_data[i];
        auto t1 = std::chrono::high_resolution_clock::now();
        cpuMsTotal += std::chrono::duration<double, std::milli>(t1 - t0).count();
        cpuFloat = s;
    }
    double cpuMs = cpuMsTotal / REPEAT;
    double reference = 0.0;
    for (int i = 0; i < N; i++) reference += h_data[i];

    // 5. Results
    int blocks = (N + THREADS - 1) / THREADS;
    printf("N = %d floats, %d blocks x %d threads\n\n", N, blocks, THREADS);
    printf("%-36s %14s %12s %12s\n", "Method", "Sum", "Time (ms)", "Rel. error");
    printf("%-36s %14.1f %12.3f %12.2e\n", "GPU atomicAdd, every thread (task)",
           gpuAtomic, msAtomic, fabs(gpuAtomic - reference) / reference);
    printf("%-36s %14.1f %12.3f %12.2e\n", "GPU block sum + 1 atomic (extra)",
           gpuBlock, msBlock, fabs(gpuBlock - reference) / reference);
    printf("%-36s %14.1f %12.3f %12.2e\n", "CPU sequential float loop",
           cpuFloat, cpuMs, fabs(cpuFloat - reference) / reference);
    printf("%-36s %14.1f %12s %12s\n\n", "CPU double loop (reference)", reference, "-", "-");

    // Float sums lose a little precision (only 24 bits of mantissa), so allow 0.1%
    bool ok = fabs(gpuAtomic - reference) / reference < 1e-3;
    printf("Verification (GPU atomic vs CPU, within 0.1%%): %s\n", ok ? "PASSED" : "FAILED");
    printf("Bonus: GPU atomic kernel %.3f ms vs CPU loop %.3f ms -> %s (%.2fx)\n", msAtomic, cpuMs,
           msAtomic < cpuMs ? "the GPU still won" : "the CPU won",
           msAtomic < cpuMs ? cpuMs / msAtomic : msAtomic / cpuMs);
    printf("Block-reduced version is %.1fx faster than the all-atomic version\n",
           msAtomic / msBlock);

    CHECK(cudaFree(d_data));
    CHECK(cudaFree(d_sum));
    free(h_data);
    return 0;
}
