// Lab 10 - Task 3 (Challenge): element-wise float add with float4 (16-byte) vector loads and stores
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

#define THREADS 256
#define REPEAT 10

// Scalar version (Lab 8): each thread loads 1 float from a and b, adds, stores 1 float
__global__ void addScalar(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// float4 version: each thread loads one float4 (4 floats = 16 bytes) from a and from b
// in a single instruction, does 4 additions, and stores one float4.
// n4 = number of float4s; the last n % 4 floats (if any) are added one by one.
__global__ void addFloat4(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = n / 4;
    const float4 *a4 = reinterpret_cast<const float4 *>(a);
    const float4 *b4 = reinterpret_cast<const float4 *>(b);
    float4 *c4 = reinterpret_cast<float4 *>(c);
    if (i < n4) {
        float4 va = a4[i];                     // loads 4 floats at once
        float4 vb = b4[i];
        float4 vc;
        vc.x = va.x + vb.x;
        vc.y = va.y + vb.y;
        vc.z = va.z + vb.z;
        vc.w = va.w + vb.w;
        c4[i] = vc;                            // stores 4 floats at once
    }
    int tail = n4 * 4 + i;                     // leftover elements when n is not a multiple of 4
    if (i < n % 4 && tail < n) c[tail] = a[tail] + b[tail];
}

float timeKernel(bool vec, const float *a, const float *b, float *c, int n) {
    int work = vec ? n / 4 : n;                                   // one thread per float4 / float
    if (vec && work < n % 4) work = n % 4;
    int blocks = (work + THREADS - 1) / THREADS;
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    float total = 0.0f;
    for (int r = 0; r <= REPEAT; r++) {                           // r = 0 is a warm-up run
        CHECK(cudaEventRecord(start));
        if (vec) addFloat4<<<blocks, THREADS>>>(a, b, c, n);
        else     addScalar<<<blocks, THREADS>>>(a, b, c, n);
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

bool verify(const float *a, const float *b, const float *c, int n) {
    for (int i = 0; i < n; i++)
        if (c[i] != a[i] + b[i]) return false;
    return true;
}

int main() {
    // Main test: 50,000,000 floats. Small test: 1,000,003 floats (NOT a multiple of 4)
    // to check that the leftover elements are handled.
    int sizes[2] = {50000000, 1000003};
    for (int s = 0; s < 2; s++) {
        int n = sizes[s];
        size_t bytes = (size_t)n * sizeof(float);
        float *h_a = (float *)malloc(bytes), *h_b = (float *)malloc(bytes);
        float *h_c = (float *)malloc(bytes);
        srand(42 + s);
        for (int i = 0; i < n; i++) {
            h_a[i] = rand() / (float)RAND_MAX;
            h_b[i] = rand() / (float)RAND_MAX;
        }
        float *d_a, *d_b, *d_c;                       // cudaMalloc memory is 256-byte aligned,
        CHECK(cudaMalloc(&d_a, bytes));              // so reading it as float4 is safe
        CHECK(cudaMalloc(&d_b, bytes));
        CHECK(cudaMalloc(&d_c, bytes));
        CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

        float ms[2];
        bool ok[2];
        for (int v = 0; v < 2; v++) {
            CHECK(cudaMemset(d_c, 0, bytes));
            ms[v] = timeKernel(v == 1, d_a, d_b, d_c, n);
            CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
            ok[v] = verify(h_a, h_b, h_c, n);
        }

        double traffic = 3.0 * bytes;                 // read a, read b, write c
        printf("n = %d floats%s\n", n, s == 1 ? " (not a multiple of 4: tail check)" : "");
        printf("%-30s %8s %10s %15s %10s\n", "Kernel", "Threads", "Time(ms)", "Bandwidth GB/s",
               "Check");
        printf("%-30s %8d %10.3f %15.1f %10s\n", "Scalar float (1 add/thread)", n, ms[0],
               traffic / (ms[0] * 1e6), ok[0] ? "PASSED" : "FAILED");
        printf("%-30s %8d %10.3f %15.1f %10s\n", "float4 (4 adds/thread)", n / 4, ms[1],
               traffic / (ms[1] * 1e6), ok[1] ? "PASSED" : "FAILED");
        printf("-> float4 speedup over scalar: %.2fx\n\n", ms[0] / ms[1]);

        CHECK(cudaFree(d_a)); CHECK(cudaFree(d_b)); CHECK(cudaFree(d_c));
        free(h_a); free(h_b); free(h_c);
    }
    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s, memory bus %d-bit\n", p.name, p.memoryBusWidth);
    return 0;
}
