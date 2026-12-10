// Lab 5 - Task 3: Dot product of two large vectors with OpenMP: result = sum(A[i] * B[i]).
// Usage: ./task11 [N]   (default N = 40,000,000)
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>

int main(int argc, char* argv[]) {
    const long long N = (argc > 1) ? atoll(argv[1]) : 40000000;   // 40 million elements
    std::vector<double> A(N), B(N);
    for (long long i = 0; i < N; i++) {
        A[i] = (i % 100) * 0.5;
        B[i] = 2.0;
    }

    // Sequential dot product
    double seq_result = 0.0;
    double start = omp_get_wtime();
    for (long long i = 0; i < N; i++) seq_result += A[i] * B[i];
    double seq_time = omp_get_wtime() - start;

    printf("Vector size : %lld elements\n", N);
    printf("CPU cores   : %d\n", omp_get_num_procs());
    printf("Sequential  : result = %.1f, time = %f s\n\n",
           seq_result, seq_time);

    // Parallel dot product: result = sum(A[i] * B[i])
    printf("Threads   Parallel Result    Time (s)   Speedup\n");
    int threads[] = {1, 2, 4, 8};
    for (int t : threads) {
        omp_set_num_threads(t);
        double result = 0.0;
        start = omp_get_wtime();
        #pragma omp parallel for reduction(+:result)
        for (long long i = 0; i < N; i++) result += A[i] * B[i];
        double par_time = omp_get_wtime() - start;
        printf("%5d %19.1f %11f %8.2fx\n", t, result, par_time,
               seq_time / par_time);
    }
    return 0;
}
