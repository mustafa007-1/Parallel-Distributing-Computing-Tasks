// Lab 7 - Task 1: Each process prints its rank and the total number of processes.
// Run with: mpirun -np 2 ./task16   (and with -np 4, -np 6)
#include <iostream>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = -1;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   // this process's ID
    MPI_Comm_size(MPI_COMM_WORLD, &size);   // total processes in the job

    std::cout << "Hello from rank " << rank
              << " out of " << size << " processes." << std::endl;

    MPI_Finalize();
    return 0;
}
