# Design Decisions Log

This file documents the major architecture and design decisions made during the parallel and distributed SpMV development.

---

## D-001: Thread Synchronization via C++20 `std::barrier`
- **Context**: The SpMV iterative method contains global reductions (normalization) and double buffering swap points which require thread synchronization.
- **Decision**: Use C++20 `std::barrier<>` rather than custom mutex-locked flags or condition variables.
- **Rationale**: C++20 barriers are implemented using low-overhead spin-locks and thread yields natively in GCC/pthreads, offering minimal synchronization overhead for $500$ iterations.

---

## D-002: Persistent Thread Pool (Spawn Once)
- **Context**: Creating and joining C++ threads at every SpMV execution or normalization stage would be extremely slow.
- **Decision**: Workers are spawned exactly once at the beginning of the timed region and run a loop for all 500 iterations, synchronizing at stage barriers.
- **Rationale**: Reduces thread creation overhead to $O(1)$ and preserves CPU thread affinity across the execution lifetime.

---

## D-003: Double-Buffered Pointer Swapping
- **Context**: Copying the normalized vector $y$ back to $x$ at each iteration is a memory copy bottleneck ($O(N)$ data movement).
- **Decision**: Maintain input and output vector buffers and swap thread-local pointers (`std::swap(local_x, local_y)`) at the end of each iteration.
- **Rationale**: Eliminates physical memory copies, reducing memory bandwidth utilization and execution time.

---

## D-004: Unified Verification & Benchmarking Suite
- **Context**: Combining correctness validation, large-scale benchmarking, CSV logging, and LaTeX table updates.
- **Decision**: Implement a unified `verify.py` python script in `benchmarks/` instead of separate files.
- **Rationale**: Ensures that no benchmark is ever logged or compiled into the LaTeX metrics table unless it has first passed the correctness validation checks (checksum and Rayleigh tests).

---

## D-005: Persistent OpenMP Parallel Region and Dynamic Tasking
- **Context**: OpenMP tasks are usually created inside a parallel region, and creating/tearing down parallel regions (`#pragma omp parallel`) at each iteration is extremely slow.
- **Decision**: Open a single persistent parallel region before the iteration loop. Inside the loop, use `#pragma omp single nowait` to dynamically spawn SpMV and normalization tasks, and `#pragma omp barrier` to coordinate stage transitions.
- **Rationale**: Reduces parallel region overhead to $O(1)$, allows concurrent task generation and execution, and uses the default thread barrier to wait for all spawned tasks to finish.

---

## D-006: 1D Block-Row Decomposition and Local Matrix Generation
- **Context**: Distributing matrix $A$ over distributed processes while maintaining memory scalability.
- **Decision**: Use 1D block-row partitioning and generate rows locally on each rank using OpenMP threads, rather than generating on root and broadcasting.
- **Rationale**: Allocating and storing only local block-rows keeps the memory footprint per node low, scaling system capacity linearly with process count. Local generation on each rank avoids massive startup message communication overhead.

---

## D-007: Collective Communication for Evolving Reductions and Shifts
- **Context**: Implementing coprime circular row shifts and input vector access in a distributed memory space.
- **Decision**: Use `MPI_Allgatherv` for global input vector reconstruction and `MPI_Alltoallv` for logical row redistribution based on circular destination owners.
- **Rationale**: The circular shift changes the physical-to-logical row mapping continuously. Each rank can compute target destination ranks deterministically. Local packing followed by a single `MPI_Alltoallv` collective communication and a sequential unpack maintains correctness for arbitrary rank counts while maximizing collective bandwidth.

---

## D-008: Collective Communication Elimination via Mathematical Refactoring
- **Context**: In Phase 3, we used `MPI_Alltoallv` in each iteration to redistribute outputs based on the coprime circular row shift. This created a high communication-to-computation ratio.
- **Decision**: Refactor the distributed SpMV loop to compute local unshifted SpMVs ($y' = A_{local} \cdot x_{global}$) on each rank, and gather $y'_{local}$ to $y'_{global}$ via a single `MPI_Allgatherv`. The circular shift is then applied locally on each rank to reconstruct $x\_global$ for the next iteration.
- **Rationale**: Eliminating `MPI_Alltoallv` cuts the collective message payload and frequency in half (saving $\approx 4$ MB of communications per iteration), completely avoids send/recv buffer packing/unpacking loop overhead, and leads to a **2x to 3x** speedup.

---

## D-009: Transition to Dynamic Scheduling for Irregular Runtimes under Shifts
- **Context**: Irregular matrices have dense row clusters. When these rows shift logical locations at epoch boundaries, any static row-block or static Block-NNZ partition becomes unbalanced.
- **Decision**: Change default scheduling for irregular matrices in C++ Threads to `dynamic` (dynamic atomic chunk fetching) instead of `nnz` or `static`.
- **Rationale**: Dynamic scheduling adapts to row evolution on-demand, allowing threads to steal/fetch work and balance load dynamically. This results in a **2.6x** speedup over static/nnz partitioning.


