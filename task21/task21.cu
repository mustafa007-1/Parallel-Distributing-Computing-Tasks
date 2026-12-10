// Lab 8 - Task 2: Square each element on the GPU, out[i] = in[i] * in[i], N = 1000.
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

__global__ void squareArray(const float *in, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = in[i] * in[i];
        if (i % 100 == 0 || i == n - 1)
            printf("out[%3d] = %6.1f^2 = %10.2f   Block %d, Thread %d\n", i, in[i], out[i],
                   blockIdx.x, threadIdx.x);
    }
}

int main() {
    float h_in[N], h_out[N];
    for (int i = 0; i < N; i++) h_in[i] = i * 0.5f;

    float *d_in, *d_out;
    CHECK(cudaMalloc(&d_in, N * sizeof(float)));
    CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CHECK(cudaMemcpy(d_in, h_in, N * sizeof(float), cudaMemcpyHostToDevice));

    int blocks = (N + THREADS - 1) / THREADS;
    printf("Launching %d blocks x %d threads for N = %d\n\n", blocks, THREADS, N);
    squareArray<<<blocks, THREADS>>>(d_in, d_out, N);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(h_out, d_out, N * sizeof(float), cudaMemcpyDeviceToHost));

    int errors = 0;
    for (int i = 0; i < N; i++) if (h_out[i] != h_in[i] * h_in[i]) errors++;
    printf("\nAll %d results checked on the CPU: %s\n", N, errors == 0 ? "PASSED" : "FAILED");

    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
    return 0;
}
