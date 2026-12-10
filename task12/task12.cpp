// Lab 6 - Task 1: Parallel sum of an array (size 1,000,000) using reduction(+:sum).
// Sequential vs parallel time measured with omp_get_wtime(), and the speedup.
#include <iostream>
#include <vector>
#include <omp.h>

int main() {
    // 1. Initialize a large array of size 1,000,000
    const int SIZE = 1000000;
    std::vector<int> arr(SIZE, 1);   // Filling the array with 1s for verification

    // Variables to hold the results
    long long seq_sum = 0;
    long long par_sum = 0;

    // 2. Sequential Sum Calculation
    double start_time = omp_get_wtime();
    for (int i = 0; i < SIZE; ++i) {
        seq_sum += arr[i];
    }
    double seq_time = omp_get_wtime() - start_time;

    // 3. Parallel Sum Calculation Using Reduction
    start_time = omp_get_wtime();
    #pragma omp parallel for reduction(+:par_sum)
    for (int i = 0; i < SIZE; ++i) {
        par_sum += arr[i];
    }
    double par_time = omp_get_wtime() - start_time;

    // 4. Calculate Performance Metrics
    double speedup = seq_time / par_time;

    // 5. Print Results
    std::cout << "=== Verification ===" << std::endl;
    std::cout << "Sequential Sum : " << seq_sum << std::endl;
    std::cout << "Parallel Sum   : " << par_sum << std::endl;
    std::cout << "Verification   : " << (seq_sum == par_sum ? "PASSED" : "FAILED")
              << "\n" << std::endl;

    std::cout << "=== Execution Performance ===" << std::endl;
    std::cout << "Threads used      : " << omp_get_max_threads() << std::endl;
    std::cout << "Sequential Time   : " << seq_time << " seconds" << std::endl;
    std::cout << "Parallel Time     : " << par_time << " seconds" << std::endl;
    std::cout << "Calculated Speedup: " << speedup << "x" << std::endl;
    return 0;
}
