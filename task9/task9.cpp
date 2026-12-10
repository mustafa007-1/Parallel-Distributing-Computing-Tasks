// Lab 5 - Task 1: Parallel sum of an array with OpenMP, compared with the sequential loop.
// Usage: ./task9 [N]   (default N = 50,000,000)
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>

int main(int argc, char* argv[]) {
    const long long N = (argc > 1) ? atoll(argv[1]) : 50000000;   // 50 million elements
    std::vector<int> arr(N);
    for (long long i = 0; i < N; i++) arr[i] = i % 10 + 1;

    // Sequential sum
    long long seq_sum = 0;
    double start = omp_get_wtime();
    for (long long i = 0; i < N; i++) seq_sum += arr[i];
    double seq_time = omp_get_wtime() - start;

    printf("Array size : %lld elements\n", N);
    printf("CPU cores  : %d\n", omp_get_num_procs());
    printf("Sequential : sum = %lld, time = %f s\n\n", seq_sum, seq_time);

    // Parallel sum using the reduction clause
    printf("Threads   Parallel Sum    Time (s)   Speedup   Correct\n");
    int threads[] = {1, 2, 4, 8};
    for (int t : threads) {
        omp_set_num_threads(t);
        long long par_sum = 0;
        start = omp_get_wtime();
        #pragma omp parallel for reduction(+:par_sum)
        for (long long i = 0; i < N; i++) par_sum += arr[i];
        double par_time = omp_get_wtime() - start;
        printf("%5d %16lld %11f %8.2fx %8s\n", t, par_sum, par_time,
               seq_time / par_time, par_sum == seq_sum ? "Yes" : "No");
    }
    return 0;
}
