// Lab 7 - Task 4: Rank 0 sends two integers to rank 1; rank 1 adds them and
// sends the result back; rank 0 prints the final sum.
// Run with: mpirun -np 2 ./task19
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

    const int TAG_DATA   = 1;   // rank 0 -> rank 1 : the two operands
    const int TAG_RESULT = 2;   // rank 1 -> rank 0 : the sum

    if (rank == 0) {
        int nums[2] = {25, 17};
        MPI_Send(nums, 2, MPI_INT, /*dest=*/1, TAG_DATA, MPI_COMM_WORLD);
        std::cout << "Rank 0 sent " << nums[0] << " and " << nums[1]
                  << " to rank 1" << std::endl;

        int sum = 0;
        MPI_Status status;
        MPI_Recv(&sum, 1, MPI_INT, /*source=*/1, TAG_RESULT, MPI_COMM_WORLD, &status);
        std::cout << "Rank 0 received final sum = " << sum
                  << " from rank " << status.MPI_SOURCE
                  << " (tag " << status.MPI_TAG << ")" << std::endl;
    } else if (rank == 1) {
        int nums[2];
        MPI_Status status;
        MPI_Recv(nums, 2, MPI_INT, /*source=*/0, TAG_DATA, MPI_COMM_WORLD, &status);
        int sum = nums[0] + nums[1];
        std::cout << "Rank 1 received " << nums[0] << " and " << nums[1]
                  << ", computed sum = " << sum << ", sending back" << std::endl;
        MPI_Send(&sum, 1, MPI_INT, /*dest=*/0, TAG_RESULT, MPI_COMM_WORLD);
    }
    // Any other ranks do nothing and go straight to MPI_Finalize.

    MPI_Finalize();
    return 0;
}
