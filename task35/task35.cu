// Lab 13 - Extra (Section C of the lab notes): Dynamic Parallelism -- a kernel launches
// child kernels. Build with: nvcc -arch=sm_75 -rdc=true task35.cu -o task35 -lcudadevrt
// Each parent thread owns a segment of a different, data-dependent length (known only at run time)
// and launches a child grid sized to that segment, without returning to the CPU.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void childKernel(int parent, int *data, int start, int len) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len) data[start + i] = parent;           // mark the element with its parent's id
    if (i == 0) printf("  child grid of parent %d: %d threads for %d elements\n",
                       parent, gridDim.x * blockDim.x, len);
}

__global__ void parentKernel(int *data, const int *starts, const int *lens) {
    int p = threadIdx.x;
    int len = lens[p];                                 // irregular work, decided at run time
    int threads = 32, blocks = (len + threads - 1) / threads;
    printf("Parent thread %d launches a child grid of %d block(s)\n", p, blocks);
    childKernel<<<blocks, threads>>>(p, data, starts[p], len);   // launched FROM the GPU
}

int main() {
    const int P = 4;
    int h_lens[P] = {5, 40, 100, 7}, h_starts[P], total = 0;
    for (int p = 0; p < P; p++) { h_starts[p] = total; total += h_lens[p]; }
    int *d_data, *d_starts, *d_lens;
    cudaMalloc(&d_data, total * sizeof(int));
    cudaMalloc(&d_starts, P * sizeof(int));
    cudaMalloc(&d_lens, P * sizeof(int));
    cudaMemset(d_data, 0xFF, total * sizeof(int));                 // -1 everywhere
    cudaMemcpy(d_starts, h_starts, P * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lens, h_lens, P * sizeof(int), cudaMemcpyHostToDevice);

    parentKernel<<<1, P>>>(d_data, d_starts, d_lens);   // the parent grid finishes only after
    cudaError_t err = cudaDeviceSynchronize();          // all its child grids have finished
    if (err != cudaSuccess) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }

    int h_data[200];
    cudaMemcpy(h_data, d_data, total * sizeof(int), cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int p = 0; p < P; p++)
        for (int i = 0; i < h_lens[p]; i++) if (h_data[h_starts[p] + i] != p) bad++;
    printf("\n%d elements written by %d child grids: %s\n", total, P,
           bad == 0 ? "PASSED" : "FAILED");
    cudaFree(d_data); cudaFree(d_starts); cudaFree(d_lens);
    return 0;
}
