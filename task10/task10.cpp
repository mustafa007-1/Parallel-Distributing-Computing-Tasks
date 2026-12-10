// Lab 5 - Task 2: Matrix-vector multiplication y = M * x with OpenMP; speedup vs sequential.
// Usage: ./task10 [N]   (default N = 6000, i.e. a 6000 x 6000 matrix)
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <omp.h>
using namespace std;

int main(int argc, char* argv[]) {
    const int N = (argc > 1) ? atoi(argv[1]) : 6000;   // 6000 x 6000 matrix
    vector<vector<double>> M(N, vector<double>(N));
    vector<double> x(N), y_seq(N), y_par(N);
    for (int i = 0; i < N; i++) {
        x[i] = (i % 10) * 0.5;
        for (int j = 0; j < N; j++) M[i][j] = ((i + j) % 7) * 0.25;
    }

    // Sequential matrix-vector multiplication: y = M * x
    double start = omp_get_wtime();
    for (int i = 0; i < N; i++) {
        double sum = 0.0;
        for (int j = 0; j < N; j++) sum += M[i][j] * x[j];
        y_seq[i] = sum;
    }
    double seq_time = omp_get_wtime() - start;

    printf("Matrix size : %d x %d\n", N, N);
    printf("CPU cores   : %d\n", omp_get_num_procs());
    printf("Sequential  : time = %f s\n\n", seq_time);

    // Parallel version: the rows are divided among the threads
    printf("Threads   Time (s)   Speedup   Max error\n");
    int threads[] = {1, 2, 4, 8};
    for (int t : threads) {
        omp_set_num_threads(t);
        start = omp_get_wtime();
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            double sum = 0.0;
            for (int j = 0; j < N; j++) sum += M[i][j] * x[j];
            y_par[i] = sum;
        }
        double par_time = omp_get_wtime() - start;
        double err = 0.0;
        for (int i = 0; i < N; i++)
            err = fmax(err, fabs(y_par[i] - y_seq[i]));
        printf("%5d %12f %8.2fx %11.1e\n", t, par_time,
               seq_time / par_time, err);
    }
    printf("\ny[0] = %.2f   y[N/2] = %.2f\n", y_seq[0], y_seq[N / 2]);
    return 0;
}
