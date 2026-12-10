// Lab 6 - Task 4: Race condition demonstration and fix with #pragma omp critical.
// 4 threads each increment a shared counter 1,000,000 times.
//   Part 1 (no synchronization): counter++ is read-add-write, so increments are lost.
//   Part 2 (#pragma omp critical): only one thread at a time runs the increment -> exact.
#include <stdio.h>
#include <omp.h>

int main() {
    const long long target = 1000000;
    const int THREADS = 4;
    const int RUNS = 3;

    printf("Expected Counter: %lld\n\n", target * THREADS);

    // Part 1: race condition (run several times to see different wrong results).
    // volatile keeps every increment as a real load/add/store, so the race shows
    // even when the compiler optimizes.
    for (int run = 1; run <= RUNS; run++) {
        volatile long long counter = 0;
        #pragma omp parallel num_threads(THREADS)
        {
            for (long long i = 0; i < target; i++) {
                counter = counter + 1;   // Race condition occurs here
            }
        }
        printf("Run %d - Actual Counter (Race Condition): %lld\n", run, (long long)counter);
    }

    // Part 2: fixed with #pragma omp critical
    long long counter = 0;
    double start = omp_get_wtime();
    #pragma omp parallel num_threads(THREADS)
    {
        for (long long i = 0; i < target; i++) {
            #pragma omp critical
            counter++;   // only one thread at a time enters this block
        }
    }
    double t = omp_get_wtime() - start;
    printf("\nActual Counter (with critical): %lld  -> %s  (%.3f s)\n", counter,
           counter == target * THREADS ? "CORRECT" : "WRONG", t);
    return 0;
}
