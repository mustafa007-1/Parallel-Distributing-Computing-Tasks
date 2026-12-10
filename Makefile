# Builds every task into build/taskN.
#   make          CPU tasks (task2 - task19): g++ with pthreads / OpenMP, mpicxx for MPI
#   make cuda     CUDA tasks (task20 - task35), needs nvcc (Colab or a machine with an NVIDIA GPU)
#   make all      both
#   make test     build the CPU tasks and run the test suite
# task1 is a shell script: bash task1/task1.sh

CXX      ?= g++
MPICXX   ?= mpicxx
NVCC     ?= nvcc
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra
NVFLAGS  ?= -O2 -arch=sm_75
BUILD    := build

THREAD_TASKS := 2 3 4 5 6 7 8
OPENMP_TASKS := 9 10 11 12 13 14 15
MPI_TASKS    := 16 17 18 19
CUDA_TASKS   := 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34
CDP_TASKS    := 35

CPU_BINS  := $(foreach t,$(THREAD_TASKS) $(OPENMP_TASKS) $(MPI_TASKS),$(BUILD)/task$(t))
CUDA_BINS := $(foreach t,$(CUDA_TASKS) $(CDP_TASKS),$(BUILD)/task$(t))

.PHONY: cpu cuda all test clean
cpu: $(CPU_BINS)
cuda: $(CUDA_BINS)
all: cpu cuda

$(BUILD):
	mkdir -p $@

# one rule per task: build/taskN <- taskN/taskN.cpp (or .cu)
define cpu_rule
$(BUILD)/task$(1): task$(1)/task$(1).cpp | $(BUILD)
	$(2) $(CXXFLAGS) $(3) $$< -o $$@
endef
define cuda_rule
$(BUILD)/task$(1): task$(1)/task$(1).cu | $(BUILD)
	$(NVCC) $(NVFLAGS) $(2) $$< -o $$@ $(3)
endef

$(foreach t,$(THREAD_TASKS),$(eval $(call cpu_rule,$(t),$(CXX),-pthread)))
$(foreach t,$(OPENMP_TASKS),$(eval $(call cpu_rule,$(t),$(CXX),-fopenmp)))
$(foreach t,$(MPI_TASKS),$(eval $(call cpu_rule,$(t),$(MPICXX),-DOMPI_SKIP_MPICXX)))
$(foreach t,$(CUDA_TASKS),$(eval $(call cuda_rule,$(t),,)))
# dynamic parallelism: relocatable device code + the device runtime library
$(foreach t,$(CDP_TASKS),$(eval $(call cuda_rule,$(t),-rdc=true,-lcudadevrt)))

test: cpu
	python3 -m unittest discover -s tests -v

clean:
	rm -rf $(BUILD)
