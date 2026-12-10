// Lab 10 - Task 1: Naive vs tiled (shared memory) matrix transpose, 4096 x 4096 floats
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

#define TILE 32
#define REPEAT 10     // timed runs per kernel, averaged (after one warm-up)

// NAIVE (from the manual): reads row by row (coalesced),
// but writes column by column -> neighbouring threads write N floats apart (UNCOALESCED)
__global__ void transposeNaive(const float *in, float *out, int N) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < N && y < N) {
        int in_idx = y * N + x;      // read row-by-row (coalesced)
        int out_idx = x * N + y;     // write column-by-column (uncoalesced)
        out[out_idx] = in[in_idx];
    }
}

// TILED (from the manual): read a 32x32 tile coalesced into shared memory,
// then write it out coalesced with blockIdx.x and blockIdx.y swapped
__global__ void transposeTiled(const float *in, float *out, int N) {
    __shared__ float tile[TILE][TILE];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < N && y < N) {
        tile[threadIdx.y][threadIdx.x] = in[y * N + x];       // 1. coalesced read
    }
    __syncthreads();                                          // whole tile loaded
    int new_x = blockIdx.y * TILE + threadIdx.x;
    int new_y = blockIdx.x * TILE + threadIdx.y;
    if (new_x < N && new_y < N) {
        out[new_y * N + new_x] = tile[threadIdx.x][threadIdx.y];   // 2. coalesced write
    }
}

// EXTRA: same as tiled, but the tile has one extra column (TILE+1). Reading a COLUMN of a
// 32x32 float tile hits the same shared-memory bank 32 times (bank conflict); the padding
// shifts each row by one bank so the 32 reads go to 32 different banks.
__global__ void transposeTiledPadded(const float *in, float *out, int N) {
    __shared__ float tile[TILE][TILE + 1];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    if (x < N && y < N) tile[threadIdx.y][threadIdx.x] = in[y * N + x];
    __syncthreads();
    int new_x = blockIdx.y * TILE + threadIdx.x;
    int new_y = blockIdx.x * TILE + threadIdx.y;
    if (new_x < N && new_y < N) out[new_y * N + new_x] = tile[threadIdx.x][threadIdx.y];
}

// Times one kernel: warm-up, then the average of REPEAT runs (ms)
float timeKernel(int which, const float *d_in, float *d_out, int N) {
    dim3 threads(TILE, TILE);                                      // 32 x 32 = 1024 threads
    dim3 blocks((N + TILE - 1) / TILE, (N + TILE - 1) / TILE);    // 128 x 128 blocks
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float total = 0.0f;
    for (int r = 0; r <= REPEAT; r++) {
        CHECK(cudaEventRecord(start));
        if (which == 0)      transposeNaive<<<blocks, threads>>>(d_in, d_out, N);
        else if (which == 1) transposeTiled<<<blocks, threads>>>(d_in, d_out, N);
        else                 transposeTiledPadded<<<blocks, threads>>>(d_in, d_out, N);
        CHECK(cudaEventRecord(stop));
        CHECK(cudaEventSynchronize(stop));
        CHECK(cudaGetLastError());
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (r > 0) total += ms;                                    // r = 0 is the warm-up
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    return total / REPEAT;
}

// Every element must satisfy out[x][y] == in[y][x]
long long countErrors(const float *in, const float *out, int N) {
    long long bad = 0;
    for (int y = 0; y < N; y++)
        for (int x = 0; x < N; x++)
            if (out[(size_t)x * N + y] != in[(size_t)y * N + x]) bad++;
    return bad;
}

int main() {
    const int N = 4096;
    const size_t bytes = (size_t)N * N * sizeof(float);

    // 1. Host matrices
    float *h_in = (float *)malloc(bytes);
    float *h_out = (float *)malloc(bytes);
    srand(42);
    for (size_t i = 0; i < (size_t)N * N; i++) h_in[i] = rand() / (float)RAND_MAX;

    // 2. Device matrices
    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, bytes));
    CHECK(cudaMalloc(&d_out, bytes));
    CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    const char *names[3] = {"transposeNaive", "transposeTiled (TILE 32)",
                            "Tiled + padding (extra)"};
    float ms[3];
    long long errors[3];
    for (int k = 0; k < 3; k++) {
        CHECK(cudaMemset(d_out, 0, bytes));                        // no stale result can pass
        ms[k] = timeKernel(k, d_in, d_out, N);
        CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));   // 3. copy back
        errors[k] = countErrors(h_in, h_out, N);                   // 4. verify every element
    }

    // 5. Results: time, effective bandwidth (read + write of the matrix), speedup
    printf("Matrix %d x %d floats (%.0f MB), blocks of %d x %d threads, %d x %d grid\n\n",
           N, N, bytes / 1e6, TILE, TILE, (N + TILE - 1) / TILE, (N + TILE - 1) / TILE);
    printf("%-26s %10s %14s %12s %14s\n", "Kernel", "Time (ms)", "Bandwidth GB/s", "Speedup",
           "Verification");
    for (int k = 0; k < 3; k++)
        printf("%-26s %10.3f %14.1f %11.2fx %14s\n", names[k], ms[k], 2.0 * bytes / (ms[k] * 1e6),
               ms[0] / ms[k], errors[k] == 0 ? "PASSED" : "FAILED");
    printf("\nSpeedup of tiled over naive: %.2fx\n", ms[0] / ms[1]);

    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));
    free(h_in);
    free(h_out);
    return 0;
}
