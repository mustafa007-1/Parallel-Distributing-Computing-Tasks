// Lab 7 - Task 3: Each process sums its own chunk of a 12-element array.
// Every process builds the same array locally (process-local memory);
// the rank decides which part each process works on.
// Run with: mpirun -np 4 ./task18   (also try -np 3 and -np 5)
#include <iostream>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = -1, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const int N = 12;
    int arr[N];
    for (int i = 0; i < N; i++) arr[i] = i + 1;   // 1, 2, ..., 12

    // Block partitioning that also handles N not divisible by size (bonus):
    // the first (N % size) ranks get one extra element.
    int base  = N / size;
    int rem   = N % size;
    int start = rank * base + (rank < rem ? rank : rem);
    int len   = base + (rank < rem ? 1 : 0);
    int end   = start + len;   // exclusive

    long partial = 0;
    for (int i = start; i < end; i++) partial += arr[i];

    if (len > 0)
        std::cout << "Rank " << rank << ": indices [" << start << ", " << end - 1
                  << "]   values " << arr[start] << ".." << arr[end - 1]
                  << "   partial sum = " << partial << std::endl;
    else
        std::cout << "Rank " << rank << ": no elements assigned, partial sum = 0"
                  << std::endl;

    MPI_Finalize();
    return 0;
}
