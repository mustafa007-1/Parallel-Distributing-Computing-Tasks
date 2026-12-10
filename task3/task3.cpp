// Lab 2 - Task 1: Multithreaded factorial calculation (pthreads).
// Each thread computes the factorial of the number passed to it as an argument;
// the main thread collects and prints the results.
#include <iostream>
#include <pthread.h>

using namespace std;

// Function to compute the factorial
void* computeFactorial(void* arg) {
    int n = *((int*)arg);
    long long* result = new long long(1);   // Dynamically allocate memory to return the result

    for (int i = 1; i <= n; i++) {
        *result *= i;
    }

    return (void*)result;
}

int main() {
    pthread_t threads[3];
    int numbers[3] = {4, 6, 9};   // Numbers to calculate factorials for

    // Create threads
    for (int i = 0; i < 3; i++) {
        pthread_create(&threads[i], NULL, computeFactorial, (void*)&numbers[i]);
    }

    // Join threads, collect, and print the results
    cout << "Main Thread Collected Results:" << endl;
    for (int i = 0; i < 3; i++) {
        void* result;
        pthread_join(threads[i], &result);   // Wait for thread to finish and capture result

        cout << "Factorial of " << numbers[i] << " is: " << *((long long*)result) << endl;

        delete (long long*)result;   // Free the dynamically allocated memory
    }

    return 0;
}
