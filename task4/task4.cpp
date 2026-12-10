// Lab 2 - Task 2: Multithreaded array search (pthreads).
// Each thread searches its own portion of the array and returns the index if found.
#include <iostream>
#include <pthread.h>
#include <cstdlib>
#include <string>

using namespace std;

#define NUM_THREADS 4
#define ARRAY_SIZE 16

int arr[ARRAY_SIZE] = {12, 34, 7, 23, 89, 5, 42, 19, 76, 2, 91, 55, 33, 8, 14, 60};
int target = 42;

// Structure to pass multiple arguments (start and end indices) to the thread
struct ThreadData {
    int start_idx;
    int end_idx;
};

// Function to search a portion of the array
void* searchArray(void* arg) {
    ThreadData* data = (ThreadData*)arg;
    int* found_index = new int(-1);   // Default to -1 (meaning not found)

    for (int i = data->start_idx; i < data->end_idx; i++) {
        if (arr[i] == target) {
            *found_index = i;
            break;
        }
    }

    return (void*)found_index;
}

int main(int argc, char* argv[]) {
    if (argc > 1) target = atoi(argv[1]);   // optional: value to search for

    pthread_t threads[NUM_THREADS];
    ThreadData thread_data[NUM_THREADS];
    int chunk_size = ARRAY_SIZE / NUM_THREADS;

    // Create threads and assign array portions
    for (int i = 0; i < NUM_THREADS; i++) {
        thread_data[i].start_idx = i * chunk_size;
        // Ensure the last thread covers the remainder of the array
        thread_data[i].end_idx = (i == NUM_THREADS - 1) ? ARRAY_SIZE : (i + 1) * chunk_size;

        pthread_create(&threads[i], NULL, searchArray, (void*)&thread_data[i]);
    }

    // Wait for all threads and check if the target was found
    int final_index = -1;
    for (int i = 0; i < NUM_THREADS; i++) {
        void* result;
        pthread_join(threads[i], &result);

        int found = *((int*)result);
        cout << "Thread " << i << " searched indices [" << thread_data[i].start_idx << ", "
             << thread_data[i].end_idx - 1 << "]: "
             << (found != -1 ? "found at " + to_string(found) : string("not found")) << endl;
        if (found != -1) {
            final_index = found;
        }

        delete (int*)result;   // Free the dynamically allocated memory
    }

    // Print final result
    if (final_index != -1) {
        cout << "Target " << target << " found at index: " << final_index << endl;
    } else {
        cout << "Target " << target << " not found in the array." << endl;
    }

    return 0;
}
