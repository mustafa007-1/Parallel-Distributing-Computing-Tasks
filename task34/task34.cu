// Lab 13 - Task 2: 1024x1024 matrix multiplication -- normal global loads vs __ldg()
// (read-only cache) for B
#include <cstdio>
#include <cstdlib>
#include <cmath>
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

#define BLOCK 16
#define REPEAT 10

// Kernel 1: standard matrix multiplication, A (M x K) * B (K x N) = C (M x N), global memory loads
__global__ void matMulNormal(const float *A, const float *B, float *C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++)
            sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

// Kernel 2: the exact same kernel, but B is read with __ldg() -> through the read-only cache
__global__ void matMulReadOnly(const float *A, const float *B, float *C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; k++)
            sum += A[row * K + k] * __ldg(&B[k * N + col]);
        C[row * N + col] = sum;
    }
}

float timeKernel(bool readOnly, const float *A, const float *B, float *C, int M, int N, int K) {
    dim3 threads(BLOCK, BLOCK);                                        // 16 x 16 = 256 threads
    dim3 blocks((N + BLOCK - 1) / BLOCK, (M + BLOCK - 1) / BLOCK);     // 64 x 64 blocks
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float total = 0.0f, ms;
    for (int r = 0; r <= REPEAT; r++) {                                // r = 0 is a warm-up
        CHECK(cudaEventRecord(start));
        if (readOnly) matMulReadOnly<<<blocks, threads>>>(A, B, C, M, N, K);
        else          matMulNormal<<<blocks, threads>>>(A, B, C, M, N, K);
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
    const int M = 1024, N = 1024, K = 1024;
    size_t bytesA = (size_t)M * K * sizeof(float), bytesB = (size_t)K * N * sizeof(float);
    size_t bytesC = (size_t)M * N * sizeof(float);

    // 1. Matrices A and B with random floats, C for the result
    float *h_A = (float *)malloc(bytesA), *h_B = (float *)malloc(bytesB);
    float *h_C1 = (float *)malloc(bytesC), *h_C2 = (float *)malloc(bytesC);
    srand(42);
    for (int i = 0; i < M * K; i++) h_A[i] = rand() / (float)RAND_MAX;
    for (int i = 0; i < K * N; i++) h_B[i] = rand() / (float)RAND_MAX;

    float *d_A, *d_B, *d_C;
    CHECK(cudaMalloc(&d_A, bytesA));
    CHECK(cudaMalloc(&d_B, bytesB));
    CHECK(cudaMalloc(&d_C, bytesC));
    CHECK(cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice));

    // 2-4. Launch each kernel (one at a time) with 16x16 blocks and time it
    CHECK(cudaMemset(d_C, 0, bytesC));
    float msNormal = timeKernel(false, d_A, d_B, d_C, M, N, K);
    CHECK(cudaMemcpy(h_C1, d_C, bytesC, cudaMemcpyDeviceToHost));
    CHECK(cudaMemset(d_C, 0, bytesC));
    float msReadOnly = timeKernel(true, d_A, d_B, d_C, M, N, K);
    CHECK(cudaMemcpy(h_C2, d_C, bytesC, cudaMemcpyDeviceToHost));

    // Verification: CPU reference (double precision) for every element, and both kernels must agree
    double *ref = (double *)calloc((size_t)M * N, sizeof(double));
    for (int i = 0; i < M; i++)
        for (int k = 0; k < K; k++) {
            double a = h_A[i * K + k];
            for (int j = 0; j < N; j++) ref[(size_t)i * N + j] += a * h_B[k * N + j];
        }
    double maxErr1 = 0, maxErr2 = 0;
    long long identical = 0;
    for (size_t i = 0; i < (size_t)M * N; i++) {
        maxErr1 = fmax(maxErr1, fabs(h_C1[i] - ref[i]));
        maxErr2 = fmax(maxErr2, fabs(h_C2[i] - ref[i]));
        if (h_C1[i] == h_C2[i]) identical++;
    }
    const double tol = 1e-2;    // sums of 1024 products ~256: float rounding is ~1e-4 to 1e-3

    double flops = 2.0 * M * N * K;
    printf("C(%d x %d) = A(%d x %d) * B(%d x %d), blocks of %d x %d threads, %d x %d grid\n\n",
           M, N, M, K, K, N, BLOCK, BLOCK, (N + BLOCK - 1) / BLOCK, (M + BLOCK - 1) / BLOCK);
    printf("%-34s %10s %8s %16s %8s\n", "Kernel", "Time (ms)", "GFLOPS", "Max error vs CPU",
           "Check");
    printf("%-34s %10.3f %8.1f %16.2e %8s\n", "matMulNormal (global loads)", msNormal,
           flops / (msNormal * 1e6), maxErr1, maxErr1 < tol ? "PASSED" : "FAILED");
    printf("%-34s %10.3f %8.1f %16.2e %8s\n", "matMulReadOnly (__ldg on B)", msReadOnly,
           flops / (msReadOnly * 1e6), maxErr2, maxErr2 < tol ? "PASSED" : "FAILED");
    printf("\nElements identical in both kernels: %lld of %d\n", identical, M * N);
    printf("Speedup of __ldg (read-only cache) over normal: %.2fx\n", msNormal / msReadOnly);

    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
    free(h_A); free(h_B); free(h_C1); free(h_C2); free(ref);
    return 0;
}
