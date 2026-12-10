// Lab 6 - Task 3: Controlling the number of OpenMP threads three ways:
//   1. environment variable  OMP_NUM_THREADS=2   (run: OMP_NUM_THREADS=2 ./task14)
//   2. runtime function      omp_set_num_threads(4)
//   3. clause                #pragma omp parallel num_threads(8)
// Priority (highest first): num_threads clause > omp_set_num_threads() > OMP_NUM_THREADS.
#include <stdio.h>
#include <omp.h>   // Standard OpenMP header

void print_thread_info(const char* method_description) {
    printf("\n--- Method: %s ---\n", method_description);
    #pragma omp parallel
    {
        int id = omp_get_thread_num();
        int total = omp_get_num_threads();
        // Master thread prints the summary total once
        if (id == 0) {
            printf("Total threads spawned: %d\n", total);
        }
        printf("Hello from Thread ID: %d\n", id);
    }
}

int main() {
    // 1. Controlled by the environment variable (nothing set in code yet).
    //    Run with: OMP_NUM_THREADS=2 ./task14
    print_thread_info("Environment Variable (OMP_NUM_THREADS)");

    // 2. Controlled by the runtime library function (overrides the environment variable)
    omp_set_num_threads(4);
    print_thread_info("Runtime Function (omp_set_num_threads(4))");

    // 3. Controlled by the inline clause (overrides both, for this region only)
    printf("\n--- Method: Clause (num_threads(8)) ---\n");
    #pragma omp parallel num_threads(8)
    {
        int id = omp_get_thread_num();
        int total = omp_get_num_threads();
        if (id == 0) {
            printf("Total threads spawned: %d\n", total);
        }
        printf("Hello from Thread ID: %d\n", id);
    }
    return 0;
}
