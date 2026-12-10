// Lab 9 - Task 3: Naive vs tiled matrix multiplication on the same matrices, and the tiled
// kernel with TILE = 8, 16 and 32. Prints the times and speedups used to answer the questions:
//  Q1 measured speedup of tiled over naive        -> "Speedup" column
//  Q2 why it is below the theoretical ~TILE x     -> the naive kernel already gets help from the
//     L1/L2 caches, and the tiled kernel pays for __syncthreads() and shared-memory loads
//  Q3 which TILE is best                          -> fastest row of the table
//  Q4 the 2nd __syncthreads() stops fast threads from overwriting a tile for the next step
//     while slower threads are still reading it; without it the results become wrong.
#include <cstdio>
#include <cstdlib>
#include <cmath>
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

#define REPEAT 10

__global__ void matMulNaive(const float *A, const float *B, float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

template <int TILE>
__global__ void matMulTiled(const float *A, const float *B, float *C, int N) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;
    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {
        int aCol = t * TILE + threadIdx.x, bRow = t * TILE + threadIdx.y;
        tileA[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();
        for (int k = 0; k < TILE; k++) sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < N && col < N) C[row * N + col] = sum;
}

// kind 0 = naive (16 x 16 blocks), otherwise the tile size; average of REPEAT runs after a warm-up
float timeRun(int kind, const float *A, const float *B, float *C, int N) {
    int b = (kind == 0) ? 16 : kind;
    dim3 threads(b, b), blocks((N + b - 1) / b, (N + b - 1) / b);
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float total = 0.0f, ms;
    for (int r = 0; r <= REPEAT; r++) {
        CHECK(cudaEventRecord(start));
        if (kind == 0)       matMulNaive<<<blocks, threads>>>(A, B, C, N);
        else if (kind == 8)  matMulTiled<8><<<blocks, threads>>>(A, B, C, N);
        else if (kind == 16) matMulTiled<16><<<blocks, threads>>>(A, B, C, N);
        else                 matMulTiled<32><<<blocks, threads>>>(A, B, C, N);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaGetLastError());
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (r > 0) total += ms;
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return total / REPEAT;
}

int main() {
    const int sizes[2] = {512, 1024};
    const int kinds[4] = {0, 8, 16, 32};
    const char *names[4] = {"Naive (16x16 blocks)", "Tiled TILE = 8", "Tiled TILE = 16",
                            "Tiled TILE = 32"};
    for (int s = 0; s < 2; s++) {
        int N = sizes[s];
        size_t bytes = (size_t)N * N * sizeof(float);
        float *h_A = (float *)malloc(bytes), *h_B = (float *)malloc(bytes);
        float *h_ref = (float *)malloc(bytes), *h_C = (float *)malloc(bytes);
        srand(42 + s);
        for (int i = 0; i < N * N; i++) {
            h_A[i] = rand() / (float)RAND_MAX;
            h_B[i] = rand() / (float)RAND_MAX;
        }
        float *d_A, *d_B, *d_C;
        CHECK(cudaMalloc(&d_A, bytes));
        CHECK(cudaMalloc(&d_B, bytes));
        CHECK(cudaMalloc(&d_C, bytes));
        CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

        printf("N = %d\n%-22s %10s %9s %8s %10s\n", N, "Kernel", "Time (ms)", "GFLOPS", "Speedup",
               "Check");
        float naiveMs = 0;
        for (int k = 0; k < 4; k++) {
            CHECK(cudaMemset(d_C, 0, bytes));
            float ms = timeRun(kinds[k], d_A, d_B, d_C, N);
            CHECK(cudaMemcpy(k == 0 ? h_ref : h_C, d_C, bytes, cudaMemcpyDeviceToHost));
            if (k == 0) naiveMs = ms;
            double maxDiff = 0;     // every tiled result must match the naive result
            if (k > 0)
                for (size_t i = 0; i < (size_t)N * N; i++)
                    maxDiff = fmax(maxDiff, fabs(h_C[i] - h_ref[i]));
            printf("%-22s %10.3f %9.1f %7.2fx %10s\n", names[k], ms, 2.0 * N * N * N / (ms * 1e6),
                   naiveMs / ms, k == 0 ? "reference" : (maxDiff < 1e-3 ? "PASSED" : "FAILED"));
        }
        printf("\n");
        CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
        free(h_A); free(h_B); free(h_ref); free(h_C);
    }
    return 0;
}
