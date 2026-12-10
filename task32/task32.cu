// Lab 11 - Task 3: Hiding transfer time with CUDA streams (50,000,000 floats, c = a + b)
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
#define REPEAT 3      // timed runs per method, averaged (after one warm-up)

// The addition kernel from Lab 8: c[i] = a[i] + b[i] for the n elements it is given
__global__ void addKernel(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

const int N = 50000000;
float *h_a, *h_b, *h_c;     // host arrays (PINNED memory, needed for real async copies)
float *d_a, *d_b, *d_c;     // device arrays

// ---- Method A: whole array at once in the DEFAULT stream -------------------------------
// Also returns the time of each step, to show where the time goes.
float runDefault(float *msH2D, float *msKernel, float *msD2H) {
    size_t bytes = (size_t)N * sizeof(float);
    cudaEvent_t e0, e1, e2, e3;
    CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
    CHECK(cudaEventCreate(&e2)); CHECK(cudaEventCreate(&e3));

    CHECK(cudaEventRecord(e0));
    CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));     // copy a and b in
    CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaEventRecord(e1));
    addKernel<<<(N + THREADS - 1) / THREADS, THREADS>>>(d_a, d_b, d_c, N);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(e2));
    CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));     // copy c out
    CHECK(cudaEventRecord(e3));
    CHECK(cudaEventSynchronize(e3));

    float total;
    CHECK(cudaEventElapsedTime(msH2D, e0, e1));
    CHECK(cudaEventElapsedTime(msKernel, e1, e2));
    CHECK(cudaEventElapsedTime(msD2H, e2, e3));
    CHECK(cudaEventElapsedTime(&total, e0, e3));
    CHECK(cudaEventDestroy(e0)); CHECK(cudaEventDestroy(e1));
    CHECK(cudaEventDestroy(e2)); CHECK(cudaEventDestroy(e3));
    return total;
}

// ---- Method B: split the array into nStreams parts, one stream per part -----------------
// In each stream: async copy its part of a and b in -> kernel on that part -> async copy out.
// Work in different streams may overlap: e.g. stream 2 copies IN while stream 1 computes or
// copies OUT (copies in and out use separate copy engines on the GPU).
float runStreams(int nStreams) {
    cudaStream_t *streams = (cudaStream_t *)malloc(nStreams * sizeof(cudaStream_t));
    for (int s = 0; s < nStreams; s++) CHECK(cudaStreamCreate(&streams[s]));

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    int part = (N + nStreams - 1) / nStreams;
    CHECK(cudaEventRecord(start));
    for (int s = 0; s < nStreams; s++) {
        int offset = s * part;
        int count = (offset + part <= N) ? part : N - offset;    // last part may be shorter
        size_t bytes = (size_t)count * sizeof(float);
        CHECK(cudaMemcpyAsync(d_a + offset, h_a + offset, bytes, cudaMemcpyHostToDevice,
                              streams[s]));
        CHECK(cudaMemcpyAsync(d_b + offset, h_b + offset, bytes, cudaMemcpyHostToDevice,
                              streams[s]));
        addKernel<<<(count + THREADS - 1) / THREADS, THREADS, 0, streams[s]>>>(
            d_a + offset, d_b + offset, d_c + offset, count);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpyAsync(h_c + offset, d_c + offset, bytes, cudaMemcpyDeviceToHost,
                              streams[s]));
    }
    // Recorded in the default stream, so it fires only after BOTH streams have finished
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));

    float ms;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    for (int s = 0; s < nStreams; s++) CHECK(cudaStreamDestroy(streams[s]));
    free(streams);
    return ms;
}

// Checks every element of c against a + b computed on the CPU
bool verify() {
    for (int i = 0; i < N; i++)
        if (h_c[i] != h_a[i] + h_b[i]) return false;
    return true;
}

int main() {
    size_t bytes = (size_t)N * sizeof(float);
    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s, copy engines (asyncEngineCount): %d\n", prop.name, prop.asyncEngineCount);
    printf("N = %d floats = %.0f MB per array (a, b and c)\n\n", N, bytes / 1e6);

    // 1. Pinned (page-locked) host memory: cudaMemcpyAsync only overlaps with pinned memory
    CHECK(cudaMallocHost(&h_a, bytes));
    CHECK(cudaMallocHost(&h_b, bytes));
    CHECK(cudaMallocHost(&h_c, bytes));
    srand(42);
    for (int i = 0; i < N; i++) {
        h_a[i] = rand() / (float)RAND_MAX;
        h_b[i] = rand() / (float)RAND_MAX;
    }
    CHECK(cudaMalloc(&d_a, bytes));
    CHECK(cudaMalloc(&d_b, bytes));
    CHECK(cudaMalloc(&d_c, bytes));

    // 2. Warm-up (first launches/copies include one-time start-up cost)
    float x, y, z;
    runDefault(&x, &y, &z);
    runStreams(2);

    // 3. Method A: default stream
    float tDef = 0, tH2D = 0, tK = 0, tD2H = 0;
    bool okDef = true;
    for (int r = 0; r < REPEAT; r++) {
        memset(h_c, 0, bytes);                       // so a stale result can't pass the check
        tDef += runDefault(&x, &y, &z);
        tH2D += x; tK += y; tD2H += z;
        okDef = okDef && verify();
    }
    tDef /= REPEAT; tH2D /= REPEAT; tK /= REPEAT; tD2H /= REPEAT;

    // 4. Method B: 2 streams (the task), plus 4 and 8 streams (extra)
    int counts[3] = {2, 4, 8};
    float tS[3];
    bool okS[3];
    for (int k = 0; k < 3; k++) {
        tS[k] = 0; okS[k] = true;
        for (int r = 0; r < REPEAT; r++) {
            memset(h_c, 0, bytes);
            tS[k] += runStreams(counts[k]);
            okS[k] = okS[k] && verify();
        }
        tS[k] /= REPEAT;
    }

    // 5. Results
    printf("Default stream breakdown: copy a,b in %.2f ms | kernel %.2f ms | "
           "copy c out %.2f ms\n\n", tH2D, tK, tD2H);
    printf("%-34s %10s %9s %13s\n", "Method", "Time (ms)", "Speedup", "Result check");
    printf("%-34s %10.2f %8.2fx %13s\n", "Default stream, whole array", tDef, 1.0,
           okDef ? "PASSED" : "FAILED");
    const char *names[3] = {"2 streams, 2 halves (task)", "4 streams (extra)",
                            "8 streams (extra)"};
    for (int k = 0; k < 3; k++)
        printf("%-34s %10.2f %8.2fx %13s\n", names[k], tS[k], tDef / tS[k],
               okS[k] ? "PASSED" : "FAILED");
    printf("\n2 streams saved %.2f ms (%.1f%%) compared with the default stream\n", tDef - tS[0],
           100.0 * (tDef - tS[0]) / tDef);

    CHECK(cudaFreeHost(h_a)); CHECK(cudaFreeHost(h_b)); CHECK(cudaFreeHost(h_c));
    CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
    return 0;
}
