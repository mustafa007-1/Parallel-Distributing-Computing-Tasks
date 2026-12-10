// Lab 3 - Task 2: Bank account simulation with mutexes.
// Several threads deposit and withdraw at the same time; a mutex makes every
// operation on the balance thread-safe, so the final balance is always exact.
#include <iostream>
#include <thread>
#include <vector>
#include <mutex>

class BankAccount {
private:
    int balance;
    std::mutex mtx;   // Mutex to protect the balance

public:
    BankAccount(int initial_balance) : balance(initial_balance) {}

    void deposit(int amount) {
        // Lock the mutex before modifying the shared resource
        std::lock_guard<std::mutex> guard(mtx);
        balance += amount;
    }

    void withdraw(int amount) {
        // Lock the mutex before checking and modifying the shared resource
        std::lock_guard<std::mutex> guard(mtx);
        if (balance >= amount) {
            balance -= amount;
        } else {
            std::cout << "Insufficient funds for withdrawal of " << amount << "\n";
        }
    }

    int get_balance() {
        // Lock the mutex before reading to ensure we get a consistent value
        std::lock_guard<std::mutex> guard(mtx);
        return balance;
    }
};

void perform_transactions(BankAccount& account) {
    // Each thread simulates multiple transactions
    for (int i = 0; i < 1000; ++i) {
        account.deposit(20);
        account.withdraw(10);
    }
}

int main() {
    int initial_amount = 1000;
    BankAccount my_account(initial_amount);

    constexpr int NUM_THREADS = 4;
    std::vector<std::thread> threads;

    std::cout << "Starting Balance: " << my_account.get_balance() << "\n\n";
    std::cout << "Executing " << NUM_THREADS << " threads...\n";
    std::cout << "Each thread makes 1000 deposits of 20 and 1000 withdrawals of 10.\n";
    std::cout << "Net gain per thread: +10,000\n\n";

    // Launch threads
    for (int i = 0; i < NUM_THREADS; ++i) {
        threads.emplace_back(perform_transactions, std::ref(my_account));
    }

    // Wait for all threads to complete
    for (auto& t : threads) {
        t.join();
    }

    // Calculate expected balance:
    // Initial (1000) + [4 threads * 1000 iterations * (20 deposit - 10 withdrawal)]
    int expected_balance = initial_amount + (NUM_THREADS * 1000 * 10);

    std::cout << "Expected Balance: " << expected_balance << "\n";
    std::cout << "Actual Balance:   " << my_account.get_balance() << "\n";

    return 0;
}
