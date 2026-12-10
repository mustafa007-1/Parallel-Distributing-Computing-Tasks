// Lab 7 - Task 2: Rank 0 sends an array of 5 integers to rank 1 (matching tag and datatype).
// Run with: mpirun -np 2 ./task17
#include <iostream>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = -1, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == 0)
            std::cerr << "Run this program with at least 2 processes." << std::endl;
        MPI_Finalize();
        return 1;
    }

    const int N = 5;
    const int tag = 100;   // same tag on both sides

    if (rank == 0) {
        int data[N] = {10, 20, 30, 40, 50};
        // count = 5, datatype = MPI_INT, destination = 1
        MPI_Send(data, N, MPI_INT, 1, tag, MPI_COMM_WORLD);
        std::cout << "Rank 0 sent array: ";
        for (int i = 0; i < N; i++) std::cout << data[i] << " ";
        std::cout << std::endl;
    } else if (rank == 1) {
        int received[N] = {0};
        MPI_Status status;
        // count = 5, datatype = MPI_INT, source = 0 (must match the send)
        MPI_Recv(received, N, MPI_INT, 0, tag, MPI_COMM_WORLD, &status);
        int count = 0;
        MPI_Get_count(&status, MPI_INT, &count);
        std::cout << "Rank 1 received " << count << " integers from rank "
                  << status.MPI_SOURCE << " (tag " << status.MPI_TAG << "): ";
        for (int i = 0; i < N; i++) std::cout << received[i] << " ";
        std::cout << std::endl;
    }

    MPI_Finalize();
    return 0;
}
