// Lab 9 - Task 2: Matrix multiplication with shared-memory tiling, TILE = 16.
// Each block loads a 16 x 16 tile of A and of B into shared memory, synchronizes, computes the
// partial dot products from the tiles, synchronizes again, and repeats along the K dimension.
// Every value loaded from global memory is now reused TILE times from fast shared memory.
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

#define TILE 16

__global__ void matMulTiled(const float *A, const float *B, float *C, int N) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {
        // Each thread loads one element of each tile (0 outside the matrix)
        int aCol = t * TILE + threadIdx.x;
        int bRow = t * TILE + threadIdx.y;
        tileA[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();                 // 1st: both tiles fully loaded before anyone reads them

        for (int k = 0; k < TILE; k++)
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        __syncthreads();                 // 2nd: everyone done reading before the next load
    }
    if (row < N && col < N) C[row * N + col] = sum;
}

int main(int argc, char **argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 1024;
    size_t bytes = (size_t)N * N * sizeof(float);

    float *h_A = (float *)malloc(bytes), *h_B = (float *)malloc(bytes);
    float *h_C = (float *)malloc(bytes);
    srand(42);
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

    dim3 threads(TILE, TILE);
    dim3 blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    matMulTiled<<<blocks, threads>>>(d_A, d_B, d_C, N);   // warm-up
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(start));
    matMulTiled<<<blocks, threads>>>(d_A, d_B, d_C, N);
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaGetLastError());
    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));

    CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    double *ref = (double *)calloc((size_t)N * N, sizeof(double));
    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++) {
            double a = h_A[i * N + k];
            for (int j = 0; j < N; j++) ref[(size_t)i * N + j] += a * h_B[k * N + j];
        }
    double maxErr = 0;
    for (size_t i = 0; i < (size_t)N * N; i++) maxErr = fmax(maxErr, fabs(h_C[i] - ref[i]));

    printf("C(%d x %d) = A x B, tiled with TILE = %d (%d x %d blocks)\n", N, N, TILE, blocks.x,
           blocks.y);
    printf("Tiled kernel time : %.3f ms  (%.1f GFLOPS)\n", ms, 2.0 * N * N * N / (ms * 1e6));
    printf("C[0][0] = %.4f   C[N-1][N-1] = %.4f\n", h_C[0], h_C[(size_t)N * N - 1]);
    printf("Max error vs CPU  : %.2e -> %s\n", maxErr, maxErr < 1e-2 ? "PASSED" : "FAILED");

    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    CHECK(cudaFree(d_A)); CHECK(cudaFree(d_B)); CHECK(cudaFree(d_C));
    free(h_A); free(h_B); free(h_C); free(ref);
    return 0;
}
