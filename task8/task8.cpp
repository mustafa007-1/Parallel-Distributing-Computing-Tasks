// Lab 4 - Task 2: Traffic light simulation with threads and a condition variable.
// The car thread waits on the condition variable until the light thread turns the light green.
#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
using namespace std;

mutex mtx;
condition_variable cv;
bool green = false;

void trafficLight() {
    cout << "Red Light\n";
    this_thread::sleep_for(chrono::seconds(2));

    {
        lock_guard<mutex> lock(mtx);
        green = true;
        cout << "Green Light\n";
    }

    cv.notify_all();
}

void car() {
    unique_lock<mutex> lock(mtx);

    cv.wait(lock, [] {
        return green;
    });

    cout << "Car is moving!\n";
}

int main() {
    thread light(trafficLight);
    thread carThread(car);

    light.join();
    carThread.join();

    return 0;
}
