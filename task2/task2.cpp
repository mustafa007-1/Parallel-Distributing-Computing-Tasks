// Lab 1 - Task 2: Sum of integers from a file.
// Reads a list of integers from the input file (first command-line argument),
// calculates their sum and writes the result to the output file (second argument).
#include <iostream>
#include <fstream>
#include <cstdlib>

int main(int argc, char* argv[]) {
    // Check that exactly two command-line arguments were provided
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_file>" << std::endl;
        return 1;
    }

    std::ifstream inFile(argv[1]);
    if (!inFile) {
        std::cerr << "Error: Could not open input file " << argv[1] << std::endl;
        return 1;
    }

    long long sum = 0;
    int number;
    int count = 0;

    // Read integers one by one until end of file
    while (inFile >> number) {
        sum += number;
        count++;
    }
    inFile.close();

    std::ofstream outFile(argv[2]);
    if (!outFile) {
        std::cerr << "Error: Could not open output file " << argv[2] << std::endl;
        return 1;
    }

    outFile << "Numbers read: " << count << std::endl;
    outFile << "Sum: " << sum << std::endl;
    outFile.close();

    std::cout << "Sum calculated successfully. Result written to " << argv[2] << std::endl;
    return 0;
}
