# Research Findings Log

This file documents key performance behaviors, unexpected bottlenecks, and data interpretations discovered during development.

---

## F-001: Sequential Baseline Performance
- **Observation**: The reference sequential implementation on benchmark sizes ($N=500\,000$, $nz=20\,000\,000$) reports comparable runtimes between regular and irregular modes:
  - Regular: **47.78 seconds**
  - Irregular: **47.10 seconds**
- **Evidence**: Baseline run logs in `runs_log.csv`.
- **Interpretation**: In sequential execution, the irregular matrix's uneven row distributions do not impact execution time because the total number of arithmetic floating-point operations (multiply-adds) remains identical. The CPU pipeline processes them in a single sequence without synchronization barriers.

---

## F-002: Static Row & NNZ Load Imbalance under Row Evolution
- **Observation**: When parallelizing SpMV using contiguous static blocks or NNZ-balanced blocks on C++ threads, irregular mode yields poor speedups (only **1.08x** speedup on 4 threads, runtime **43.65 seconds**).
- **Evidence**: `threads_4` run entry in `runs_log.csv`.
- **Interpretation**: Under irregular mode, non-zero elements are concentrated in dense blocks at the top of the matrix. NNZ partitioning balances the workload at `row_shift = 0`. However, as the matrix evolves (row shifts at epoch boundaries every 25 iterations), the dense block is circularly shifted to different thread ranges. Since threads are synchronized with a barrier at each iteration, the execution time is bound by the slowest thread. In every epoch, some thread gets assigned the dense block and bottlenecks the barrier synchronization.

---

## F-003: Dynamic Work Stealing Success
- **Observation**: Switching from static/NNZ-balanced scheduling to dynamic atomic counter scheduling on C++ threads reduces irregular runtime from **43.65 seconds** to **14.72 seconds** (increasing speedup from **1.08x** to **3.20x** on 4 threads).
- **Evidence**: `threads_4_dynamic` run entry in `runs_log.csv`.
- **Interpretation**: Dynamic atomic chunking dynamically distributes row blocks (chunk size = 64) on-demand. When a thread is assigned a dense block, other threads dynamically pick up and compute more of the remaining sparse blocks, resolving the load imbalance and reducing barrier wait overhead.

---

## F-004: NUMA & Hyper-Threading Scaling Limits
- **Observation**: Scaling thread counts beyond single-socket boundaries shows clear efficiency drops:
  - 10 threads (single-socket): **7.50x** speedup (efficiency: 75%)
  - 20 threads (two-sockets): **11.36x** speedup (efficiency: 56.8%)
  - 40 threads (Hyper-Threading): **12.36x** speedup (efficiency: 30.9%)
- **Evidence**: Scaling runs log entries from 2 to 40 threads.
- **Interpretation**: 
  - The drop in efficiency at 20 threads is due to **NUMA boundaries**; data access crossing sockets via inter-socket interconnects increases latency and contentions.
  - The saturation at 40 threads occurs because SpMV is **memory-bandwidth bound**. Sharing physical core resources (execution pipes and caches) using Hyper-Threading does not provide additional memory bandwidth.

---

## F-005: OpenMP Tasks Granularity Sweep
- **Observation**: Changing task chunk size at 4 threads significantly impacts OpenMP SpMV runtime:
  - Chunk = 256 (Fine): **18.90 seconds** (Speedup: **2.53x**)
  - Chunk = 1024 (Medium): **15.27 seconds** (Speedup: **3.13x**)
  - Chunk = 4096 (Coarse): **14.56 seconds** (Speedup: **3.28x**)
- **Evidence**: OpenMP chunk sweep runs in `runs_log.csv`.
- **Interpretation**: 
  - A fine chunk size (256 rows) creates $1953$ tasks per SpMV phase. The task creation and scheduling queue management overhead in the OpenMP runtime dominates, degrading performance.
  - A coarse chunk size (4096 rows) creates only $122$ tasks, which drastically reduces runtime management overhead. Since $122$ tasks are still sufficient to balance $4$ threads ($\sim 30$ tasks per thread), the dynamic load balancing remains highly effective and achieves the best runtime.

---

## F-006: OpenMP Task Migration and Queue Contention at High Thread Counts
- **Observation**: Unlike C++ threads which scale up to 40 threads, OpenMP Tasks performance saturates at 10 threads (**8.60s** / **5.55x** speedup) and severely degrades at 20 threads (**8.70s** / **5.49x** speedup) and 40 threads (**12.39s** / **3.86x** speedup).
- **Evidence**: OpenMP thread scaling runs (10t, 20t, 40t) in `runs_log.csv`.
- **Interpretation**: 
  - **Task Queue Contention**: As the thread count increases to 20 and 40, all threads compete for the OpenMP runtime's central task queues. Lock contention and atomic synchronization inside the runtime scheduler become a massive bottleneck.
  - **Task Migration (Locality Loss)**: In C++ threads, workers are persistent and process contiguous data ranges (preserving CPU cache warmth). In OpenMP, tasks are dynamically stolen by any thread. A task operating on rows 0-1024 may run on Socket 0 in one iteration and on Socket 1 in the next, causing constant cache invalidations and expensive inter-socket remote memory reads across the NUMA link.

---

## F-007: Hybrid MPI + OpenMP Communication Overhead and Load Imbalance
- **Observation**: The Hybrid MPI + OpenMP implementation performs slower than pure C++ Threads on a single node:
  - 4 ranks, 10 threads/rank (40 cores total) achieves a speedup of **4.18x** (regular) and **3.57x** (irregular).
  - 2 ranks, 20 threads/rank (40 cores total) achieves a speedup of **2.87x** (regular) and **2.75x** (irregular).
  - For 4 ranks and 2 threads, irregular mode (speedup **1.75x**) is significantly slower than regular mode (speedup **3.21x**).
- **Evidence**: MPI scaling runs logged in `runs_log.csv` and metrics in `table_metrics.tex`.
- **Interpretation**: 
  - **Bandwidth/Copy Bottleneck**: At $N=500\,000$, every iteration requires an `MPI_Allgatherv` of the 4 MB global input vector $x$ and an `MPI_Alltoallv` redistribution of 4 MB of output elements. This collective message traffic sum is $\approx 8$ MB per iteration, totaling 4 GB across 500 iterations. On a single node, copying this volume of data via shared-memory loopback collective calls introduces massive latency and memory bus contention compared to shared-memory thread-pools which share data via pointers.
  - **Process-Level Static Partitioning**: While local SpMV uses OpenMP dynamic scheduling, MPI ranks are statically partitioned. Shifting the dense block across boundaries dynamically shifts the core workload to a single MPI rank. This rank bottlenecks the collective communication barriers, forcing all other ranks to sit idle. This is why irregular scaling is considerably poorer than regular scaling under MPI (e.g. 4r 2t).

---

## F-008: 2D Density Scaling Sweep (Varying N and Density)
- **Observation**: When scaling both matrix size $N$ and non-zero counts $nz$ across three density regimes ($D = nz/N \in \{4, 40, 1000\}$) in both regular and irregular modes, we observe the following characteristics:
  1. **Low Density Regime ($D = 4$)**: Runtimes are very short (Seq $\le 0.44$s). C++ Threads (20t) achieve speedups of 1.84x - 8.22x (scaling up as $N$ grows and amortizes barrier latency). However, Hybrid MPI (4r 5t) exhibits severe parallel slowdown (under 0.59x speedup) because the communication overhead of collective exchanges (Allgatherv and Alltoallv) dwarfs the sub-millisecond local compute step.
  2. **Medium Density Regime ($D = 40$)**: MPI starts to achieve parallel speedups ($1.69\text{x}$ at $N=5000$, and $4.27\text{x}$ at $N=500\,000$). However, irregular mode introduces a significant bottleneck under MPI, dropping speedup to **2.90x** (from **4.27x**) due to process-level load imbalance under row evolution. C++ Threads' loop-level dynamic schedule is unaffected, yielding **11.53x** speedup.
  3. **High Density Regime ($D = 1000$)**: For regular matrices, MPI collectives are fully amortized due to the high computational work, achieving near-perfect scaling: **10.14x** speedup (at $N=5000$) and **9.01x** speedup (at $N=20000$), matching C++ Threads (**10.28x** and **9.96x**). But in irregular mode, the concentrated dense blocks bottleneck the static MPI processes under shifts, dropping MPI speedup to **4.68x** and **4.80x**, while C++ Threads' dynamic scheduling keeps speedup high at **8.70x** and **9.40x**.
- **Evidence**: Run data logged during the 2D density scaling sweep.
- **Interpretation**: 
  - **Sparsity Limit (Latency Bound)**: At very low average non-zeros per row, SpMV is dominated by row traversal loop overhead and memory latency. Collective communication cost and synchronization barrier latencies exceed the actual local compute time, resulting in parallel slowdown.
  - **Density Limit (Amortized Overhead)**: As the average number of elements per row increases, the computational workload increases. In this regime, the ratio of collective communication payload to floating-point work decreases dramatically (improving by up to 100x), allowing both parallel and distributed runs to achieve high parallel efficiency.
  - **Decomposition Imbalance under Evolution**: Because C++ threads dynamically fetch row chunks inside a shared memory space, dynamic load balancing is extremely effective at balancing shifted dense rows. MPI ranks, however, are statically row-partitioned. When the dense hot-spot shifts across process boundaries, a single rank bottlenecks the collectives, exposing the limits of static MPI decomposition for evolving matrices.

---

## F-009: Collective Communication Elimination Speedups
- **Observation**: Refactoring the Hybrid MPI implementation to eliminate `MPI_Alltoallv` and its associated send/recv buffer packing/unpacking loop latency in favor of a single `MPI_Allgatherv` of unshifted output vectors and local permutation shifts yields an immediate **2x to 3x** speedup. For instance, the irregular benchmark runtime for Ranks=2, Threads=10 dropped from **18.78 s** to **6.92 s** (speedup increased from **2.51x** to **6.80x**), and Ranks=2, Threads=20 reached **9.43x** speedup (4.99 s) in irregular mode.
- **Evidence**: `mpi_opt` vs `mpi_old_comparison` logged in `runs_log.csv`.
- **Interpretation**: Under the new mathematical formulation, each rank computes local unshifted SpMVs. Since a circular shift is a simple index permutation, gathering the unshifted vector once per iteration is sufficient to construct the next iteration's input vector locally on all ranks. This completely bypasses the process-to-process data redistribution step (`MPI_Alltoallv`), cutting network payloads in half and eliminating CPU overhead of sorting and packing elements.

---

## F-010: Dynamic Load Balancing Resolution under Matrix Evolution
- **Observation**: Changing the default scheduling policy for Threads irregular mode from `nnz` to `dynamic` reduced execution time from **41.93 s** to **15.65 s** on 4 threads (a **2.6x** speedup).
- **Evidence**: `threads_opt` run entry comparison in `runs_log.csv`.
- **Interpretation**: In dynamic scheduling, threads pull row chunks on-demand. When the dense block shifts, threads that pick up heavier chunks compute fewer rows while other threads process the remaining rows, balancing the work dynamically. In static or nnz-static scheduling, the hard partition is built at `row_shift = 0`. Once shifts happen, load balance is destroyed, resulting in severe thread starvation at barriers. Dynamic scheduling completely resolves this workload evolution imbalance.





