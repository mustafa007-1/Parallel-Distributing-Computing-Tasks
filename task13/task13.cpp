// Lab 6 - Task 2: Matrix (1000 x 1000) times vector (1000); the outer loop is
// parallelized with #pragma omp parallel for and compared with the sequential version.
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <omp.h>

// Define the size of the matrix and vector
const int SIZE = 1000;

int main() {
    // Allocate memory for matrix and vectors using std::vector to avoid stack overflow
    std::vector<std::vector<double>> matrix(SIZE, std::vector<double>(SIZE));
    std::vector<double> vec(SIZE);
    std::vector<double> result_seq(SIZE, 0.0);
    std::vector<double> result_par(SIZE, 0.0);

    // Initialize the matrix and vector with some values
    for (int i = 0; i < SIZE; ++i) {
        vec[i] = i * 0.5;
        for (int j = 0; j < SIZE; ++j) {
            matrix[i][j] = (i + j) * 0.1;
        }
    }

    // --- Sequential Implementation ---
    auto start_seq = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < SIZE; ++i) {
        for (int j = 0; j < SIZE; ++j) {
            result_seq[i] += matrix[i][j] * vec[j];
        }
    }
    auto end_seq = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration_seq = end_seq - start_seq;

    // --- Parallel Implementation ---
    auto start_par = std::chrono::high_resolution_clock::now();
    // Parallelize the outer loop
    #pragma omp parallel for
    for (int i = 0; i < SIZE; ++i) {
        for (int j = 0; j < SIZE; ++j) {
            result_par[i] += matrix[i][j] * vec[j];
        }
    }
    auto end_par = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration_par = end_par - start_par;

    // --- Verification ---
    bool correct = true;
    for (int i = 0; i < SIZE; ++i) {
        if (std::abs(result_seq[i] - result_par[i]) > 1e-9) {
            correct = false;
            break;
        }
    }

    // --- Print Results ---
    if (correct) {
        std::cout << "Verification: SUCCESS (Sequential and Parallel results match)\n";
    } else {
        std::cout << "Verification: FAILURE (Results mismatch)\n";
    }

    double speedup = duration_seq.count() / duration_par.count();
    std::cout << "Threads used    : " << omp_get_max_threads() << "\n";
    std::cout << "Sequential Time : " << duration_seq.count() << " ms\n";
    std::cout << "Parallel Time   : " << duration_par.count() << " ms\n";
    std::cout << "Speedup Achieved: " << speedup << "x\n";
    return 0;
}
