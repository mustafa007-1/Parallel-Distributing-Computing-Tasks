// Lab 4 - Task 1: Producer-consumer problem with condition variables.
// The producer waits while the bounded buffer is full; the consumer waits while it is empty.
#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <chrono>

const int BUFFER_SIZE = 5;
const int NUM_ITEMS = 10;

std::queue<int> buffer;

std::mutex mtx;
std::condition_variable cond_producer;
std::condition_variable cond_consumer;

void producer() {
    for (int i = 1; i <= NUM_ITEMS; ++i) {
        std::unique_lock<std::mutex> lock(mtx);

        // Wait if the buffer is full
        cond_producer.wait(lock, [] {
            return buffer.size() < BUFFER_SIZE;
        });

        // Produce an item
        buffer.push(i);

        std::cout << "Producer produced: " << i << std::endl;

        // Notify the consumer
        cond_consumer.notify_one();

        lock.unlock();

        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}

void consumer() {
    for (int i = 1; i <= NUM_ITEMS; ++i) {
        std::unique_lock<std::mutex> lock(mtx);

        // Wait if the buffer is empty
        cond_consumer.wait(lock, [] {
            return !buffer.empty();
        });

        // Consume an item
        int item = buffer.front();
        buffer.pop();

        std::cout << "Consumer consumed: " << item << std::endl;

        // Notify the producer
        cond_producer.notify_one();

        lock.unlock();

        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
}

int main() {
    std::thread producerThread(producer);
    std::thread consumerThread(consumer);

    producerThread.join();
    consumerThread.join();

    std::cout << "Production and consumption completed." << std::endl;

    return 0;
}
