"""Integration tests: build every task, run it from outside the project directory and
check its output.

CPU tasks (task1 - task19) always run. CUDA tasks (task20 - task35) are compiled when
nvcc is available and also run when an NVIDIA GPU is present; otherwise they are skipped.
Run with:  python3 -m unittest discover -s tests -v
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUILD = PROJECT_ROOT / "build"
HAVE_NVCC = shutil.which("nvcc") is not None
HAVE_GPU = HAVE_NVCC and subprocess.run(
    ["nvidia-smi"], capture_output=True).returncode == 0 if shutil.which("nvidia-smi") else False


def make(*targets):
    subprocess.run(["make", "-C", str(PROJECT_ROOT), "-j2", *targets], check=True,
                   capture_output=True, text=True)


class CpuTasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        make("cpu")
        cls.workdir = tempfile.mkdtemp(prefix="pdc_tests_")   # run from outside the project
        cls.env = dict(os.environ)
        if hasattr(os, "geteuid") and os.geteuid() == 0:     # OpenMPI refuses root by default
            cls.env.update(OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.workdir, ignore_errors=True)

    def run_task(self, task, *args, env=None, timeout=120):
        result = subprocess.run([str(BUILD / task), *map(str, args)], cwd=self.workdir,
                                capture_output=True, text=True, timeout=timeout,
                                env=env or self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def mpirun(self, task, n):
        result = subprocess.run(["mpirun", "--oversubscribe", "-np", str(n), str(BUILD / task)],
                                cwd=self.workdir, capture_output=True, text=True, timeout=120,
                                env=self.env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    # ---------------- Lab 1 ----------------
    def test_task1_runs_50_linux_commands(self):
        out = subprocess.run(["bash", str(PROJECT_ROOT / "task1" / "task1.sh")], cwd=self.workdir,
                             capture_output=True, text=True, timeout=120).stdout
        self.assertEqual(len(re.findall(r"^\s*\d+\. \$ ", out, re.M)), 50)
        self.assertIn("Commands executed: 50", out)
        self.assertIn("Mustafa Waheed is my name", out)

    def test_task2_sums_integers_from_file(self):
        output = Path(self.workdir) / "output.txt"
        self.run_task("task2", PROJECT_ROOT / "task2" / "input.txt", output)
        self.assertEqual(output.read_text(), "Numbers read: 6\nSum: 162\n")
        bad = subprocess.run([str(BUILD / "task2")], capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)          # usage error without arguments

    # ---------------- Lab 2 ----------------
    def test_task3_factorials(self):
        out = self.run_task("task3")
        for n, f in ((4, 24), (6, 720), (9, 362880)):
            self.assertIn(f"Factorial of {n} is: {f}", out)

    def test_task4_parallel_search(self):
        self.assertIn("Target 42 found at index: 6", self.run_task("task4"))
        self.assertIn("Target 60 found at index: 15", self.run_task("task4", 60))
        self.assertIn("Target 99 not found in the array.", self.run_task("task4", 99))

    # ---------------- Lab 3 ----------------
    def test_task5_counter_with_and_without_mutex(self):
        out = self.run_task("task5")
        counts = [int(c) for c in re.findall(r"Actual Count: (\d+)", out)]
        self.assertIn("Expected Count: 4000000", out)
        self.assertLessEqual(counts[0], 4000000)       # races can only lose updates
        self.assertEqual(counts[1], 4000000)           # the mutex version is always exact

    def test_task6_bank_account(self):
        out = self.run_task("task6")
        self.assertIn("Expected Balance: 41000", out)
        self.assertIn("Actual Balance:   41000", out)

    # ---------------- Lab 4 ----------------
    def test_task7_producer_consumer(self):
        out = self.run_task("task7")
        produced = [int(x) for x in re.findall(r"Producer produced: (\d+)", out)]
        consumed = [int(x) for x in re.findall(r"Consumer consumed: (\d+)", out)]
        self.assertEqual(produced, list(range(1, 11)))
        self.assertEqual(consumed, list(range(1, 11)))   # FIFO order, nothing lost
        self.assertIn("Production and consumption completed.", out)

    def test_task8_traffic_light(self):
        out = self.run_task("task8").split("\n")
        self.assertEqual(out[:3], ["Red Light", "Green Light", "Car is moving!"])

    # ---------------- Lab 5 ----------------
    def test_task9_parallel_array_sum(self):
        out = self.run_task("task9", 1000003)
        self.assertIn("sum = 5500006", out)
        self.assertEqual(len(re.findall(r"5500006 .* Yes", out)), 4)

    def test_task10_matrix_vector(self):
        out = self.run_task("task10", 301)
        errors = [float(e) for e in re.findall(r"^\s*\d+\s+\S+\s+\S+x\s+(\S+)\s*$", out, re.M)]
        self.assertEqual(len(errors), 4)
        self.assertTrue(all(e == 0.0 for e in errors))

    def test_task11_dot_product(self):
        out = self.run_task("task11", 1000000)   # sum of (i % 100) * 0.5 * 2.0
        self.assertIn("result = 49500000.0", out)
        self.assertEqual(out.count("49500000.0"), 5)

    # ---------------- Lab 6 ----------------
    def test_task12_reduction_sum(self):
        out = self.run_task("task12")
        self.assertIn("Parallel Sum   : 1000000", out)
        self.assertIn("Verification   : PASSED", out)

    def test_task13_matrix_vector_1000(self):
        self.assertIn("Verification: SUCCESS", self.run_task("task13"))

    def test_task14_thread_count_priority(self):
        env = dict(self.env, OMP_NUM_THREADS="2")
        totals = [int(t) for t in re.findall(r"Total threads spawned: (\d+)",
                                             self.run_task("task14", env=env))]
        self.assertEqual(totals, [2, 4, 8])   # env var < omp_set_num_threads < num_threads clause

    def test_task15_race_and_critical_fix(self):
        out = self.run_task("task15")
        races = [int(c) for c in re.findall(r"Race Condition\): (\d+)", out)]
        self.assertEqual(len(races), 3)
        self.assertTrue(all(c <= 4000000 for c in races))
        self.assertIn("Actual Counter (with critical): 4000000  -> CORRECT", out)

    # ---------------- Lab 7 (MPI) ----------------
    def test_task16_hello_ranks(self):
        for n in (2, 4, 6):
            out = self.mpirun("task16", n)
            ranks = sorted(int(r) for r in re.findall(rf"Hello from rank (\d+) out of {n} ", out))
            self.assertEqual(ranks, list(range(n)))

    def test_task17_send_array(self):
        out = self.mpirun("task17", 2)
        self.assertIn("Rank 1 received 5 integers from rank 0 (tag 100): 10 20 30 40 50", out)

    def test_task18_chunk_sums(self):
        for n in (3, 4, 5):
            out = self.mpirun("task18", n)
            sums = [int(s) for s in re.findall(r"partial sum = (\d+)", out)]
            self.assertEqual(len(sums), n)
            self.assertEqual(sum(sums), 78)   # 1 + 2 + ... + 12, also when 12 % n != 0

    def test_task19_round_trip_sum(self):
        out = self.mpirun("task19", 2)
        self.assertIn("Rank 0 received final sum = 42 from rank 1 (tag 2)", out)


@unittest.skipUnless(HAVE_NVCC, "nvcc not installed (CUDA tasks need the CUDA toolkit)")
class CudaTasks(unittest.TestCase):
    def test_cuda_tasks_compile(self):
        make("cuda")
        for t in range(20, 36):
            self.assertTrue((BUILD / f"task{t}").exists(), f"task{t} was not built")

    @unittest.skipUnless(HAVE_GPU, "no NVIDIA GPU available to run the CUDA tasks")
    def test_cuda_tasks_pass_their_own_checks(self):
        make("cuda")
        for t in range(20, 36):
            out = subprocess.run([str(BUILD / f"task{t}")], capture_output=True, text=True,
                                 timeout=600).stdout
            with self.subTest(task=t):
                self.assertNotIn("FAILED", out)
                self.assertNotIn("CUDA error", out)
                self.assertRegex(out, r"PASSED|YES")


if __name__ == "__main__":
    unittest.main()
