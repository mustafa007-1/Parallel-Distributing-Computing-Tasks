# Parallel & Distributed Computing Labs

This repository contains the Parallel & Distributed Computing Lab 1 – Lab 13 task implementations, numbered as one continuous series of tasks (`task1` – `task35`).

| Tasks | Lab | Topic |
|---|---|---|
| `task1` – `task2` | Lab 1 | Linux commands and C++ basics |
| `task3` – `task4` | Lab 2 | POSIX threads (pthreads) |
| `task5` – `task6` | Lab 3 | Mutexes and synchronization |
| `task7` – `task8` | Lab 4 | Condition variables |
| `task9` – `task11` | Lab 5 | Introduction to OpenMP |
| `task12` – `task15` | Lab 6 | Practical OpenMP: reduction, threads, race conditions |
| `task16` – `task19` | Lab 7 | MPI (distributed memory) |
| `task20` – `task23` | Lab 8 | CUDA basics: element-wise kernels and parallel reduction |
| `task24` – `task26` | Lab 9 | CUDA matrix multiplication: naive vs shared-memory tiling |
| `task27` – `task29` | Lab 10 | Memory coalescing, occupancy, `float4` |
| `task30` – `task32` | Lab 11 | Atomics and CUDA streams |
| `task33` – `task35` | Lab 13 | Warp shuffles, read-only cache, dynamic parallelism |

## Setup Instructions

1. Install a C++ compiler with OpenMP (GCC) and OpenMPI:
   ```bash
   sudo apt install build-essential openmpi-bin libopenmpi-dev
   ```
   The CUDA tasks (`task20` – `task35`) need the CUDA toolkit (`nvcc`) and an NVIDIA GPU. Without a GPU, use Google Colab (see step 4).

2. Build the tasks. Every task is compiled into `build/taskN`:
   ```bash
   make          # CPU tasks: task2 – task19 (pthreads, OpenMP, MPI)
   make cuda     # CUDA tasks: task20 – task35 (compiled for the T4, -arch=sm_75)
   make all      # both
   ```

3. Run any task from the project root or another working directory. For example:
   ```bash
   bash task1/task1.sh                              # 50 Linux commands in a temporary folder
   ./build/task2 task2/input.txt output.txt         # sum of integers from a file
   ./build/task9                                    # OpenMP array sum (optional size: ./build/task9 1000000)
   OMP_NUM_THREADS=2 ./build/task14                 # thread-count priority
   mpirun -np 4 ./build/task16                      # MPI tasks (add --oversubscribe on small machines)
   ./build/task27                                   # CUDA tasks
   ```

4. Run the CUDA tasks on Google Colab: open `notebooks/Run_CUDA_Tasks_on_Colab.ipynb` in Colab, choose **Runtime → Change runtime type → T4 GPU**, then **Run all**. It clones this repository, runs `make cuda` and runs every CUDA task.

5. Run the integration tests:
   ```bash
   make test     # or: python3 -m unittest discover -s tests -v
   ```
   The tests build every CPU task, run it from outside the project directory and check its output:
   - exact results, e.g. 4,000,000 with the mutex and with `#pragma omp critical`;
   - thread-count priority (2 / 4 / 8);
   - MPI runs with 2 – 6 processes, including chunk sums when 12 is not divisible by the process count.

   CUDA tasks are compiled when `nvcc` is available, and run when an NVIDIA GPU is present. GitHub Actions runs the CPU test suite and compiles every CUDA task (the runners have no GPU) on pushes and pull requests.

## Task Implementations

Each task is implemented in its own folder.

### Lab 1 — Linux & C++
- **`task1.sh`:** Runs 50 distinct Linux commands, each printed with a one-line description: files and directories, viewing and editing, text processing, and system information. Everything runs inside a temporary folder that is deleted afterwards. Interactive programs (`top`, `nano`, `vim`, `less`, `htop`) run in a non-interactive form.
- **`task2.cpp`:** Reads a list of integers from the file given as the first command-line argument, sums them and writes the count and sum to the file given as the second argument. Prints a usage message if the arguments are missing. Reference: `task2/input.txt` → `Numbers read: 6`, `Sum: 162`.

### Lab 2 — POSIX Threads
- **`task3.cpp`:** Each `pthread` computes the factorial of the number passed to it (4, 6, 9) and returns it through `pthread_join`; the main thread collects and prints the results (24, 720, 362880).
- **`task4.cpp`:** 4 threads each search one quarter of a 16-element array and return the index if they find the target. Reference: 42 is found at index 6 by thread 1. Optional argument: the value to search for.

### Lab 3 — Mutexes
- **`task5.cpp`:** 4 threads increment a shared counter 1,000,000 times each, first without synchronization and then with a `std::mutex`. Reference run from the journal: 1,154,471 of 4,000,000 counted without the mutex (9.7 ms), and exactly 4,000,000 with it (155.4 ms). The mutex is correct but slower.
- **`task6.cpp`:** A thread-safe `BankAccount` (deposits, withdrawals and balance reads all lock the mutex). 4 threads each make 1000 deposits of 20 and 1000 withdrawals of 10: expected and actual balance 41,000.

### Lab 4 — Condition Variables
- **`task7.cpp`:** Producer–consumer with a bounded buffer of 5: the producer waits on `cond_producer` while the buffer is full, and the consumer waits on `cond_consumer` while it is empty. All 10 items are consumed in order.
- **`task8.cpp`:** Traffic light: the car thread waits on a condition variable until the light thread switches from red to green and calls `notify_all()`.

### Lab 5 — OpenMP
- **`task9.cpp`:** Array sum (50,000,000 elements) with `reduction(+:par_sum)` on 1, 2, 4 and 8 threads, compared with the sequential loop. Reference: sum 275,000,000 on every thread count.
- **`task10.cpp`:** Matrix-vector multiplication (6000 × 6000) with `#pragma omp parallel for` over the rows: time, speedup and maximum error vs the sequential result (0).
- **`task11.cpp`:** Dot product of two 40,000,000-element vectors with `reduction(+:result)`. Reference: 1,980,000,000.0.

The journal runs were made on a single-core VM, so the speedups there are ≈ 0.9 – 1×. On a multi-core CPU the time drops with the thread count until memory bandwidth becomes the limit. All three tasks take an optional size argument.

### Lab 6 — Practical OpenMP
- **`task12.cpp`:** Sum of 1,000,000 elements, sequential vs `reduction(+:sum)`, timed with `omp_get_wtime()`, verified, with the speedup.
- **`task13.cpp`:** 1000 × 1000 matrix times a vector, outer loop parallelized, verified against the sequential result, with the speedup.
- **`task14.cpp`:** Sets the number of threads three ways: `OMP_NUM_THREADS=2`, `omp_set_num_threads(4)` and the `num_threads(8)` clause. Each region prints its thread IDs and team size (2, 4, 8). Priority: the clause beats the runtime function, which beats the environment variable.
- **`task15.cpp`:** 4 threads increment a shared counter 1,000,000 times each with no synchronization, 3 times (wrong totals every run). The fixed version uses `#pragma omp critical` and always gives 4,000,000.

### Lab 7 — MPI
- **`task16.cpp`:** Every process prints its rank and the number of processes. Try 2, 4 and 6 processes; the output order changes between runs because the processes run independently.
- **`task17.cpp`:** Rank 0 sends an array of 5 integers to rank 1 with a matching tag (100) and datatype (`MPI_INT`). Rank 1 checks the count with `MPI_Get_count` and prints the values.
- **`task18.cpp`:** Each process sums its own chunk of a 12-element array. It prints its rank, the chunk boundaries and the partial sum, with no collective reduction. Bonus: when 12 is not divisible by the process count, the first `12 % size` ranks get one extra element. Reference with 4 processes: 6, 15, 24, 33 (total 78).
- **`task19.cpp`:** Rank 0 sends two integers (25, 17) to rank 1, which adds them and sends the sum back with a different tag. Rank 0 prints 42.

### Lab 8 — CUDA Basics
Like the lab's hello example, each kernel prints sample results with the block and thread that computed them (N = 1000, 4 blocks of 256 threads). Every result is then checked on the CPU.
- **`task20.cu`:** Element-wise add, `c[i] = a[i] + b[i]`.
- **`task21.cu`:** Square each element, `out[i] = in[i] * in[i]`.
- **`task22.cu`:** Element-wise multiply, `c[i] = a[i] * b[i]`.
- **`task23.cu`:** Maximum of 1000 integers with a shared-memory tree reduction. Each block reduces its 256 values (spare threads hold `INT_MIN`), then a second launch reduces the block maxima on the GPU. Verified against the CPU.

### Lab 9 — Matrix Multiplication
- **`task24.cu`:** Naive kernel (one thread per element of C, everything read from global memory), 1024 × 1024, 16 × 16 blocks, timed with `cudaEvent`, verified against a CPU multiplication.
- **`task25.cu`:** Shared-memory tiling with TILE = 16. It loads tiles of A and B, runs `__syncthreads()`, computes the partial dot products, runs `__syncthreads()` again, and repeats along K. Matrix sizes that are not a multiple of the tile are handled too.
- **`task26.cu`:** Naive vs tiled with TILE = 8, 16 and 32 on 512 × 512 and 1024 × 1024. Prints time, GFLOPS and speedup over naive, and checks that every tiled result equals the naive one. The answers to the four lab questions are in the file header:
  - the speedup is below the theoretical ≈ TILE× because of caches and synchronization costs;
  - the second `__syncthreads()` stops threads overwriting a tile that others are still reading.

### Lab 10 — Coalescing & Occupancy
- **`task27.cu`:** 4096 × 4096 transpose, naive (uncoalesced column writes) vs tiled through shared memory. Extra: a padded `tile[32][33]` version without bank conflicts.
- **`task28.cu`:** Element-wise add on 50,000,000 ints with 32, 128, 256 and 1024 threads per block. Run without shared memory, with dynamic shared memory (`extern __shared__`, `threads * sizeof(int)`), and with an extra 48 KB per block. Occupancy comes from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.
- **`task29.cu`:** `float4` vector add vs scalar add (50,000,000 floats), plus a 1,000,003-element test that checks the leftover elements.

Reference (Tesla T4, `notebooks/Lab10_Coalescing_and_Occupancy.ipynb`):
- **Transpose:** naive 2.148 ms, tiled 1.741 ms (1.23×), padded 0.772 ms (2.78×).
- **Block size:** 256 threads fastest (2.287 ms); 32 threads gives 50 % occupancy (4.997 ms).
- **1024 threads with dynamic shared memory:** 2.346 → 2.813 ms with occupancy unchanged (4 KB per block). With 48 KB per block, occupancy drops to 3 % at 32 threads (40.2 ms).
- **`float4`:** 0.96× (the kernel is memory-bound).

### Lab 11 — Atomics & Streams
- **`task30.cu`:** Sum of 10,000,000 floats where every thread does `atomicAdd` on one global variable. Bonus: compared with a CPU loop. Extra: a block-sum version with one atomic per block.
- **`task31.cu`:** Maximum of 5,000,000 positive and negative integers with `atomicMax`. `max_val` is set to `INT_MIN` with `cudaMemcpy`, because `cudaMemset` can't produce it. Verified against the CPU.
- **`task32.cu`:** 50,000,000-float add split across 2 CUDA streams (`cudaMemcpyAsync` + kernel + copy back per half, pinned host memory), compared with the default stream. Extra: 4 and 8 streams.

Reference (Tesla T4, `notebooks/Lab11_Atomics_and_Streams.ipynb`):

| Task | Result |
|---|---|
| atomicAdd sum | 27.752 ms vs CPU loop 14.430 ms: the CPU won (1.92×); one atomic per block: 0.379 ms (73.3× faster) |
| atomicMax | 1,073,741,783, same as the CPU (PASSED) |
| Streams | default 50.10 ms → 2 streams 43.55 ms (−13.1 %), 4 streams 40.54 ms, 8 streams 39.72 ms |

### Lab 13 — Warp Shuffles & Dynamic Parallelism
- **`task33.cu`:** Sum of 10,000,000 ints:
  - **Method A:** every thread does `atomicAdd` on one global counter (A2: the same with the compiler's warp aggregation prevented).
  - **Method B:** the warp-shuffle reduction (`__shfl_down_sync`, offsets 16 → 1, then warp sums through shared memory), followed by a CPU sum of the block results.

  Both are timed with `cudaEvent` and checked to give the same total as a CPU loop.
- **`task34.cu`:** 1024 × 1024 matrix multiplication with 16 × 16 blocks, `matMulNormal` vs `matMulReadOnly` (`__ldg()` on B, through the read-only cache). Prints both times and the speedup, and verifies every element against a CPU multiplication. On the T4 the read-only cache and L1 are the same hardware, so expect a speedup close to 1×.
- **`task35.cu`:** Extra (Section C of the lab notes): dynamic parallelism. A parent kernel launches child grids sized from data known only at run time. Built with `-rdc=true -lcudadevrt`.

`task33` also has a Method A2. nvcc quietly turns Method A's `atomicAdd` to a single address into a warp shuffle reduction plus one atomic per warp (5 `SHFL.BFLY` + 1 `RED` in the SASS). A2 uses an address the compiler cannot prove is uniform, so every thread really performs its own atomic.

Reference (Tesla T4, `notebooks/Lab13_Warp_Shuffles_and_ReadOnly_Cache.ipynb`):

| Task | Result |
|---|---|
| Warp shuffle vs atomics | all sums 494,911,821 (PASSED); shuffle 0.346 ms vs one atomic per thread 13.710 ms (39.59×, or 24.56× including the CPU finishing step); atomicAdd as compiled 0.465 ms (1.34×) |
| `__ldg` | normal 3.848 ms vs `__ldg` 4.324 ms (0.89×): no gain, because on the T4 the read-only cache and L1 are the same hardware |
| Dynamic parallelism | 4 child grids launched from the GPU wrote all 152 elements (PASSED) |

The Lab 8 and 9 tasks check their own results (PASSED / FAILED); run them on a GPU (for example with the Colab notebook) for timings.

Compiled programs go to `build/`, which is excluded from version control.
