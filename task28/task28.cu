// Lab 10 - Task 2: Effect of block size on occupancy and time (element-wise add, 50,000,000 ints),
//         then the same with dynamic shared memory (extern __shared__)
#include <cstdio>
#include <cstdlib>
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

#define REPEAT 10

// Element-wise add from Lab 8 (ints): c[i] = a[i] + b[i]
__global__ void addKernel(const int *a, const int *b, int *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// Same add, using DYNAMIC shared memory: its size is not fixed in the code but given
// at launch time as the 3rd <<< >>> parameter (threads * sizeof(int) bytes).
__global__ void addKernelShared(const int *a, const int *b, int *c, int n) {
    extern __shared__ int s[];                    // size set at launch
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s[tid] = (i < n) ? a[i] : 0;                  // stage a[i] in shared memory
    __syncthreads();                              // whole block waits here
    if (i < n) c[i] = s[tid] + b[i];
}

const int N = 50000000;
int *h_a, *h_b, *h_c, *d_a, *d_b, *d_c;

// mode 0 = no shared memory, 1 = dynamic shared memory of threads*sizeof(int),
// mode 2 = EXTRA: dynamic shared memory of 48 KB per block (to show the shared-memory limit)
float timeRun(int mode, int threads) {
    int blocks = (N + threads - 1) / threads;
    size_t smem = (mode == 0) ? 0 : (mode == 1) ? threads * sizeof(int) : 48 * 1024;
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float total = 0.0f;
    for (int r = 0; r <= REPEAT; r++) {                           // r = 0 is a warm-up run
        CHECK(cudaEventRecord(start));
        if (mode == 0) addKernel<<<blocks, threads>>>(d_a, d_b, d_c, N);
        else           addKernelShared<<<blocks, threads, smem>>>(d_a, d_b, d_c, N);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaGetLastError());
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (r > 0) total += ms;
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return total / REPEAT;
}

// Blocks that fit on one SM at the same time, as computed by the CUDA occupancy calculator
int blocksPerSM(int mode, int threads) {
    size_t smem = (mode == 0) ? 0 : (mode == 1) ? threads * sizeof(int) : 48 * 1024;
    int n = 0;
    if (mode == 0) CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, addKernel, threads, 0));
    else CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, addKernelShared, threads, smem));
    return n;
}

bool verify() {
    for (int i = 0; i < N; i++)
        if (h_c[i] != h_a[i] + h_b[i]) return false;
    return true;
}

int main() {
    size_t bytes = (size_t)N * sizeof(int);
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    int maxWarps = p.maxThreadsPerMultiProcessor / 32;
    printf("GPU: %s | %d SMs | max %d threads (%d warps) per SM | max %d blocks per SM\n",
           p.name, p.multiProcessorCount, p.maxThreadsPerMultiProcessor, maxWarps,
           p.maxBlocksPerMultiProcessor);
    printf("Shared memory: %zu KB per SM, %zu KB per block (default limit)\n\n",
           p.sharedMemPerMultiprocessor / 1024, p.sharedMemPerBlock / 1024);

    // 1. 50 million integers
    h_a = (int *)malloc(bytes); h_b = (int *)malloc(bytes); h_c = (int *)malloc(bytes);
    srand(42);
    for (int i = 0; i < N; i++) { h_a[i] = rand() % 1000; h_b[i] = rand() % 1000; }
    CHECK(cudaMalloc(&d_a, bytes)); CHECK(cudaMalloc(&d_b, bytes)); CHECK(cudaMalloc(&d_c, bytes));
    CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    int sizes[4] = {32, 128, 256, 1024};
    const char *titles[3] = {"A) No shared memory",
                             "B) Dynamic shared memory, threads * sizeof(int) per block",
                             "C) EXTRA: dynamic shared memory, 48 KB per block"};
    float best[3];
    int bestT[3];
    for (int mode = 0; mode < 3; mode++) {
        printf("%s\n", titles[mode]);
        printf("%8s %12s %12s %14s %14s %10s %8s\n", "Threads", "Shared/block", "Blocks/SM",
               "Active warps", "Occupancy", "Time(ms)", "Check");
        best[mode] = 1e30f;
        for (int k = 0; k < 4; k++) {
            int t = sizes[k];
            size_t smem = (mode == 0) ? 0 : (mode == 1) ? t * sizeof(int) : 48 * 1024;
            int bps = blocksPerSM(mode, t);
            int warps = bps * t / 32;
            CHECK(cudaMemset(d_c, 0, bytes));
            float ms = timeRun(mode, t);
            CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
            bool ok = verify();
            printf("%8d %9zu B %12d %8d of %-3d %13.0f%% %10.3f %8s\n", t, smem, bps, warps,
                   maxWarps, 100.0 * warps / maxWarps, ms, ok ? "PASSED" : "FAILED");
            if (ms < best[mode]) { best[mode] = ms; bestT[mode] = t; }
        }
        printf("-> fastest: %d threads per block (%.3f ms)\n\n", bestT[mode], best[mode]);
    }

    CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
    free(h_a); free(h_b); free(h_c);
    return 0;
}
