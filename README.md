# Iterative SpMV multiplication on Evolving Sparse Matrices

This repository contains the sequential, shared-memory, and distributed hybrid implementations of an iterative Sparse Matrix-Vector (SpMV) multiplication on dynamically evolving matrices using the Compressed Sparse Row (CSR) format.

## Repository Structure

```text
OneShot_proj/
├── README.md                  # Comprehensive run & build instructions (this file)
├── BREAKDOWN.md               # PDF requirements analysis
├── newplan.md                 # Development roadmap and checklists
├── baseline/
│   ├── iterative_SpMV.cpp     # Sequential reference SpMV
│   ├── matrix_generation.hpp  # Matrix pattern and values generator (header-only)
│   ├── utils.hpp              # CLI arguments and validation helpers (header-only)
│   └── Makefile               # Compiles 'seq'
├── parallel_threads/
│   ├── iterative_SpMV_threads.cpp # Phase 2A: Persistent thread pool and std::barrier
│   └── Makefile               # Compiles 'threads_parallel'
├── parallel_openmp/
│   ├── iterative_SpMV_openmp.cpp  # Phase 2B: Persistent OpenMP parallel region & dynamic tasking
│   └── Makefile               # Compiles 'omp_parallel'
├── distributed_mpi/
│   ├── iterative_SpMV_mpi.cpp # Phase 4 optimized Hybrid MPI (collective communication elimination)
│   ├── iterative_SpMV_mpi_old.cpp # Phase 3 baseline Hybrid MPI (for comparison)
│   └── Makefile               # Compiles both 'mpi_parallel' and 'mpi_parallel_old'
├── benchmarks/
│   ├── verify.py              # Correctness validation and logging coordinator
│   ├── run_scaling.sh         # Dynamic thread scaling automation sweep script
│   ├── run_openmp_scaling.sh  # OpenMP task granularity & scaling sweep script
│   ├── run_mpi_scaling.sh     # Hybrid MPI processes/threads scaling sweep script
│   └── runs_log.csv           # Automated CSV log of all execution results
├── logs/
│   ├── findings.md            # Documented performance discoveries and NUMA bottlenecks
│   └── decisions.md           # Architecture and design decisions
└── report/
    ├── report.tex             # Academic LaTeX report template
    ├── table_metrics.tex      # Auto-generated metrics table parsed from benchmarks CSV
    └── notes/
        └── hardware.md        # Hardware specifications log
```

---

## Compilation

We compile all binaries with GCC version 12.x using `-O3 -march=native -std=c++20` optimization flags. Makefiles are provided for each version.

### 1. Sequential Baseline
```bash
make -C baseline
```
*Output binary*: `baseline/seq`

### 2. Shared-Memory C++ Threads
```bash
make -C parallel_threads
```
*Output binary*: `parallel_threads/threads_parallel`

### 3. Shared-Memory OpenMP Tasks
```bash
make -C parallel_openmp
```
*Output binary*: `parallel_openmp/omp_parallel`

### 4. Distributed Hybrid MPI + OpenMP
```bash
make -C distributed_mpi
```
*Output binaries*:
- `distributed_mpi/mpi_parallel` (Phase 4 optimized version)
- `distributed_mpi/mpi_parallel_old` (Phase 3 baseline version for comparison)

---

## Run and Execution Parameters

Every binary shares the same core matrix generation parameters:
* `-n <N>`: Matrix size (dimension of $N \times N$ matrix).
* `-nz <K>`: Total number of non-zero elements.
* `-m <regular|irregular>`: Matrix generation mode. Regular partitions non-zeros evenly across rows. Irregular concentrates non-zeros in dense blocks (causing load imbalance).
* `-s <seed>`: (Optional) Random seed, default `111`.
* `--dump-vector <FILE>`: (Optional) Path to dump the final normalized vector.

### 1. Sequential
```bash
./baseline/seq -n 500000 -nz 20000000 -m regular
```

### 2. C++ Threads
Provides a thread-count option and scheduling policy:
* `-t <threads>`: Number of worker threads, default `4`.
* `--schedule <static|nnz|dynamic>`: Row assignment scheduler. In irregular mode, the default has been updated to `dynamic` because coping with circular row shift evolution dynamically balances workloads and prevents high barrier wait time compared to static or NNZ-static policies.
```bash
./parallel_threads/threads_parallel -n 500000 -nz 20000000 -m irregular -t 20 --schedule dynamic
```

### 3. OpenMP Tasks
Provides a thread-count option and task chunk size:
* `-t <threads>`: Number of threads per parallel region.
* `--chunk <chunk>`: Task chunk size (rows per task), default `1024`.
```bash
./parallel_openmp/omp_parallel -n 500000 -nz 20000000 -m irregular -t 20 --chunk 1024
```

### 4. Distributed Hybrid MPI + OpenMP
Provides a thread-count per process and must be run via `mpirun`:
* `-t <threads>`: OpenMP threads per MPI rank.

Run the optimized version (using collective communication elimination):
```bash
mpirun -np 4 --oversubscribe ./distributed_mpi/mpi_parallel -n 500000 -nz 20000000 -m irregular -t 10
```

Run the old comparison baseline (using `MPI_Alltoallv` logical row redistribution):
```bash
mpirun -np 4 --oversubscribe ./distributed_mpi/mpi_parallel_old -n 500000 -nz 20000000 -m irregular -t 10
```

---

## Verification & Automated Sweeps

We enforce strict validation rules: no benchmark result is logged to `benchmarks/runs_log.csv` or imported into the LaTeX table unless it passes correctness check tolerances (Rayleigh quotient matching $< 10^{-11}$).

### Automated Verification Script (`verify.py`)
Run the unified verify script directly on any target binary:
```bash
# Verify C++ threads
python3 benchmarks/verify.py --binary ./parallel_threads/threads_parallel --name my_threads_run --type threads --threads 20 --sched-policy dynamic

# Verify OpenMP tasks
python3 benchmarks/verify.py --binary ./parallel_openmp/omp_parallel --name my_omp_run --type openmp --threads 20 --chunk 1024

# Verify Hybrid MPI
python3 benchmarks/verify.py --binary ./distributed_mpi/mpi_parallel --name my_mpi_run --type mpi --ranks 4 --threads 10
```

### Running Automated Scaling sweeps
Scripts are provided to automate thread sweeps and log results directly:
```bash
# Runs C++ Threads scaling sweep (2 to 40 threads)
./benchmarks/run_scaling.sh

# Runs OpenMP Tasks scaling & granularity sweeps
./benchmarks/run_openmp_scaling.sh

# Runs Hybrid MPI process/thread scaling sweep
./benchmarks/run_mpi_scaling.sh
```

---

## Generating Academic Report

The academic report LaTeX source is located in the `report/` directory. Runtimes and speedups are parsed directly from the log and update `report/table_metrics.tex` automatically on every verification run.

To compile the report into a PDF, run the following commands on a machine with a LaTeX distribution (e.g. TeX Live) installed:
```bash
cd report/
pdflatex report.tex
pdflatex report.tex  # Second run resolves cross-references
```
This compiles the source into `report.pdf`.
