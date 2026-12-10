// Lab 3 - Task 1: Parallel counter with and without synchronization.
// NUM_THREADS threads each increment a shared counter ITER times. Without a mutex
// the increments race and updates are lost; with a mutex the count is exact but slower.
#include <iostream>
#include <thread>
#include <vector>
#include <mutex>
#include <chrono>

constexpr int NUM_THREADS = 4;
constexpr int ITER = 1000000;

// volatile: every ++ is a real load/add/store, so the race shows even with -O2
// (without it the optimizer can turn the whole loop into one addition)
volatile long long shared_var_unsync = 0;
long long shared_var_sync = 0;
std::mutex mtx;

// Unsynchronized function (Race Condition)
void incrementer_unsync() {
    for (int i = 0; i < ITER; i++) {
        shared_var_unsync = shared_var_unsync + 1;   // read, add, write: not atomic
    }
}

// Synchronized function (Thread-Safe)
void incrementer_sync() {
    for (int i = 0; i < ITER; i++) {
        std::lock_guard<std::mutex> guard(mtx);
        shared_var_sync++;
    }
}

int main() {
    std::cout << "Expected Count: " << (NUM_THREADS * ITER) << "\n\n";

    // ------------------------------------------------------------
    // Test 1: Without Synchronization
    // ------------------------------------------------------------
    auto start_unsync = std::chrono::high_resolution_clock::now();

    std::vector<std::thread> threads_unsync;
    for (int i = 0; i < NUM_THREADS; i++) {
        threads_unsync.emplace_back(incrementer_unsync);
    }
    for (auto& t : threads_unsync) {
        t.join();
    }

    auto end_unsync = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> time_unsync = end_unsync - start_unsync;

    std::cout << "--- Without Synchronization ---\n";
    std::cout << "Actual Count: " << shared_var_unsync << "\n";
    std::cout << "Time Taken:   " << time_unsync.count() << " ms\n\n";

    // ------------------------------------------------------------
    // Test 2: With Synchronization (Mutex)
    // ------------------------------------------------------------
    auto start_sync = std::chrono::high_resolution_clock::now();

    std::vector<std::thread> threads_sync;
    for (int i = 0; i < NUM_THREADS; i++) {
        threads_sync.emplace_back(incrementer_sync);
    }
    for (auto& t : threads_sync) {
        t.join();
    }

    auto end_sync = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> time_sync = end_sync - start_sync;

    std::cout << "--- With Synchronization (Mutex) ---\n";
    std::cout << "Actual Count: " << shared_var_sync << "\n";
    std::cout << "Time Taken:   " << time_sync.count() << " ms\n";

    return 0;
}
