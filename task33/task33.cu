// Lab 13 - Task 1: Sum of 10,000,000 ints -- Method A (atomicAdd on one global counter)
//         vs Method B (warp shuffle reduction into block sums, finished on the CPU)
#include <cstdio>
#include <cstdlib>
#include <chrono>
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

#define THREADS 256
#define REPEAT 10      // timed runs per method, averaged (after one warm-up)

// METHOD A: every thread adds its value to ONE global counter.
// All 10M atomicAdd calls hit the same address, so the hardware serializes them.
__global__ void atomicSum(const int *d_in, int *global_sum, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) atomicAdd(global_sum, d_in[i]);
}

// METHOD A2: the same one-atomic-per-thread idea, with the compiler's shortcut switched off.
// nvcc quietly optimizes Method A: because every thread provably targets the same address, it sums
// each warp with shuffles first and issues ONE atomic per warp (in the SASS: 5 SHFL.BFLY + 1 RED).
// Here the address depends on the data (the values are 0-99, so (v < 0) is always 0 and every
// thread still adds to global_sum[0]), which the compiler cannot prove is the same for the whole
// warp -- so every thread really performs its own atomic and the threads wait in line.
__global__ void atomicSumPerThread(const int *d_in, int *global_sum, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        int v = d_in[i];
        atomicAdd(&global_sum[v < 0], v);
    }
}

// METHOD B: the lab's warp shuffle reduction (one partial sum per block)
__global__ void warpReduceSum(const int *d_in, int *d_out, int N) {
    // 1. Load data into a register (threads past the end contribute 0)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int val = (i < N) ? d_in[i] : 0;

    // 2. Warp shuffle: each step adds the value of the thread 'offset' lanes ahead
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);

    // 3. Lane 0 of each warp now holds its warp's sum -> store it in shared memory
    __shared__ int warpSums[32];               // max 32 warps per block (1024 threads)
    int lane = threadIdx.x % 32;               // thread id within the warp (0-31)
    int wid = threadIdx.x / 32;                // warp id within the block
    if (lane == 0) warpSums[wid] = val;
    __syncthreads();                           // wait for all warps

    // 4. The first warp reduces the warp sums with another shuffle
    if (wid == 0) {
        int sharedVal = (lane < (blockDim.x / 32)) ? warpSums[lane] : 0;
        for (int offset = 16; offset > 0; offset /= 2)
            sharedVal += __shfl_down_sync(0xFFFFFFFF, sharedVal, offset);
        if (lane == 0) d_out[blockIdx.x] = sharedVal;   // final block sum
    }
}

int main() {
    const int N = 10000000;
    const int blocks = (N + THREADS - 1) / THREADS;          // 39,063 blocks

    // 1. 10,000,000 random integers on the host (0..99, so the total fits in an int)
    int *h_in = (int *)malloc(N * sizeof(int));
    srand(42);
    for (int i = 0; i < N; i++) h_in[i] = rand() % 100;

    // CPU reference sum (also timed, for comparison)
    auto c0 = std::chrono::high_resolution_clock::now();
    long long cpuSum = 0;
    for (int i = 0; i < N; i++) cpuSum += h_in[i];
    auto c1 = std::chrono::high_resolution_clock::now();
    double cpuMs = std::chrono::duration<double, std::milli>(c1 - c0).count();

    // 2. Allocate GPU memory and copy the array to the device
    int *d_in, *d_sum, *d_blockSums;
    CHECK(cudaMalloc(&d_in, N * sizeof(int)));
    CHECK(cudaMalloc(&d_sum, 2 * sizeof(int)));        // [1] only for Method A2's index
    CHECK(cudaMalloc(&d_blockSums, blocks * sizeof(int)));
    CHECK(cudaMemcpy(d_in, h_in, N * sizeof(int), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float ms;

    // 3. METHOD A: atomicAdd, timed with cudaEvent
    float atomicMs = 0.0f;
    int atomicResult = 0;
    for (int r = 0; r <= REPEAT; r++) {                        // r = 0 is the warm-up
        CHECK(cudaMemset(d_sum, 0, 2 * sizeof(int)));          // counter must start at 0
        CHECK(cudaEventRecord(start));
        atomicSum<<<blocks, THREADS>>>(d_in, d_sum, N);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaGetLastError());
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (r > 0) atomicMs += ms;
    }
    atomicMs /= REPEAT;
    CHECK(cudaMemcpy(&atomicResult, d_sum, sizeof(int), cudaMemcpyDeviceToHost));

    // 3b. METHOD A2: one real atomic per thread (no compiler aggregation)
    float perThreadMs = 0.0f;
    int perThreadResult = 0;
    for (int r = 0; r <= REPEAT; r++) {
        CHECK(cudaMemset(d_sum, 0, 2 * sizeof(int)));
        CHECK(cudaEventRecord(start));
        atomicSumPerThread<<<blocks, THREADS>>>(d_in, d_sum, N);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaGetLastError());
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (r > 0) perThreadMs += ms;
    }
    perThreadMs /= REPEAT;
    CHECK(cudaMemcpy(&perThreadResult, d_sum, sizeof(int), cudaMemcpyDeviceToHost));

    // 4. METHOD B: warp shuffle kernel -> block sums, then the CPU adds the block sums
    float shuffleMs = 0.0f;
    for (int r = 0; r <= REPEAT; r++) {
        CHECK(cudaEventRecord(start));
        warpReduceSum<<<blocks, THREADS>>>(d_in, d_blockSums, N);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaGetLastError());
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (r > 0) shuffleMs += ms;
    }
    shuffleMs /= REPEAT;
    int *h_blockSums = (int *)malloc(blocks * sizeof(int));
    auto f0 = std::chrono::high_resolution_clock::now();
    CHECK(cudaMemcpy(h_blockSums, d_blockSums, blocks * sizeof(int), cudaMemcpyDeviceToHost));
    long long shuffleResult = 0;
    for (int b = 0; b < blocks; b++) shuffleResult += h_blockSums[b];   // CPU finishes the sum
    auto f1 = std::chrono::high_resolution_clock::now();
    double finishMs = std::chrono::duration<double, std::milli>(f1 - f0).count();

    // 5. Results
    printf("N = %d random integers (0-99), %d blocks of %d threads\n\n", N, blocks, THREADS);
    printf("%-40s %12s %14s %8s\n", "Method", "Time (ms)", "Sum", "Check");
    printf("%-40s %12.3f %14lld %8s\n", "CPU sequential loop (reference)", cpuMs, cpuSum, "-");
    printf("%-40s %12.3f %14d %8s\n", "A) atomicAdd on one global counter", atomicMs,
           atomicResult, atomicResult == cpuSum ? "PASSED" : "FAILED");
    printf("%-40s %12.3f %14d %8s\n", "A2) atomicAdd, one per thread", perThreadMs,
           perThreadResult, perThreadResult == cpuSum ? "PASSED" : "FAILED");
    printf("%-40s %12.3f %14lld %8s\n", "B) Warp shuffle kernel (block sums)", shuffleMs,
           shuffleResult, shuffleResult == cpuSum ? "PASSED" : "FAILED");
    printf("   + copy %d block sums back & CPU add %8.3f\n", blocks, finishMs);
    printf("\nAll methods give the same sum: %s\n",
           (atomicResult == shuffleResult && perThreadResult == shuffleResult &&
            shuffleResult == cpuSum) ? "YES" : "NO");
    printf("Speedup of B over A  (atomicAdd as compiled, 1 atomic per warp):  %.2fx\n",
           atomicMs / shuffleMs);
    printf("Speedup of B over A2 (1 atomic per thread, threads wait in line): %.2fx\n",
           perThreadMs / shuffleMs);
    printf("Speedup of B over A2, including the CPU finishing step:            %.2fx\n",
           perThreadMs / (shuffleMs + finishMs));

    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_sum)); CHECK(cudaFree(d_blockSums));
    free(h_in); free(h_blockSums);
    return 0;
}
