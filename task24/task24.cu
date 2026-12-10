// Lab 9 - Task 1: Naive matrix multiplication C = A x B (1024 x 1024).
// Each thread computes one element of C by reading a full row of A and a full column of B
// directly from global memory. 16 x 16 thread blocks, timed with cudaEvent, verified on the CPU.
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

#define BLOCK 16

__global__ void matMulNaive(const float *A, const float *B, float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;   // 2D global index
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++)
            sum += A[row * N + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

int main(int argc, char **argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 1024;
    size_t bytes = (size_t)N * N * sizeof(float);

    // 1. Host matrices with random values
    float *h_A = (float *)malloc(bytes), *h_B = (float *)malloc(bytes);
    float *h_C = (float *)malloc(bytes);
    srand(42);
    for (int i = 0; i < N * N; i++) {
        h_A[i] = rand() / (float)RAND_MAX;
        h_B[i] = rand() / (float)RAND_MAX;
    }

    // 2. Device memory and copies
    float *d_A, *d_B, *d_C;
    CHECK(cudaMalloc(&d_A, bytes));
    CHECK(cudaMalloc(&d_B, bytes));
    CHECK(cudaMalloc(&d_C, bytes));
    CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    // 4. 16 x 16 blocks, enough blocks to cover the matrix
    dim3 threads(BLOCK, BLOCK);
    dim3 blocks((N + BLOCK - 1) / BLOCK, (N + BLOCK - 1) / BLOCK);

    // 6. Time with cudaEvent (one warm-up launch first)
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    matMulNaive<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(start));
    matMulNaive<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaGetLastError());
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    // 5. Copy back and verify against a CPU multiplication (double precision)
    CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    double *ref = (double *)calloc((size_t)N * N, sizeof(double));
    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++) {
            double a = h_A[i * N + k];
            for (int j = 0; j < N; j++) ref[(size_t)i * N + j] += a * h_B[k * N + j];
        }
    double maxErr = 0;
    for (size_t i = 0; i < (size_t)N * N; i++) maxErr = fmax(maxErr, fabs(h_C[i] - ref[i]));

    printf("C(%d x %d) = A x B, %d x %d blocks of %d x %d threads\n", N, N, blocks.x, blocks.y,
           BLOCK, BLOCK);
    printf("Naive kernel time : %.3f ms  (%.1f GFLOPS)\n", ms, 2.0 * N * N * N / (ms * 1e6));
    printf("C[0][0] = %.4f   C[N-1][N-1] = %.4f\n", h_C[0], h_C[(size_t)N * N - 1]);
    printf("Max error vs CPU  : %.2e -> %s\n", maxErr, maxErr < 1e-2 ? "PASSED" : "FAILED");

    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
    free(h_A); free(h_B); free(h_C); free(ref);
    return 0;
}
