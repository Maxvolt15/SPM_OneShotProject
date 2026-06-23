Recommended repository structure

Keep the code and the research artifacts separated:

SPMProject/
├── sequential/
│   ├── iterative_SpMV.cpp
│   ├── matrix_generation.hpp
│   └── utils.hpp
├── parallel_threads/
│   ├── iterative_SpMV_threads.cpp
│   └── Makefile
├── parallel_openmp/
│   ├── iterative_SpMV_openmp.cpp
│   └── Makefile
├── distributed_mpi/
│   ├── iterative_SpMV_mpi.cpp
│   └── Makefile
├── benchmarks/
│   ├── verify.py
│   ├── run_benchmarks.py
│   ├── generate_tables.py
│   └── results.csv
├── logs/
│   ├── checkpoints.csv
│   ├── findings.md
│   ├── decisions.md
│   ├── bugs.md
│   └── experiments.md
└── report/
    ├── report.tex
    ├── table_metrics.tex
    ├── figures/
    └── notes/

This structure is designed so the report can be generated from the same benchmark artifacts you create during development.

Batch 0 — Research environment setup
Goal

Build a reproducible baseline environment before touching parallel code.

What to do
Record hardware details with lscpu, numactl --hardware, free -h, and uname -a.
Put the raw output in report/notes/hardware.md.
Document:
CPU model
sockets
cores and hardware threads
cache hierarchy
NUMA layout
memory size
compiler version
MPI version if available
Why this matters

The assignment expects experiments to be reported on the spmcluster, and the performance discussion must include hardware-aware analysis such as communication, reduction, and redistribution costs.

Deliverables
hardware.md
compiler.txt
cluster_notes.md
Checkpoint
CP-000: Environment recorded
Batch 1 — Sequential baseline audit
Goal

Turn the provided sequential implementation into a fully trusted baseline.

The project explicitly says the provided sequential reference implementation must be used as the reference for algorithm and correctness.

Tasks
1.1 Build and run
Compile the sequential code with the exact compiler flags you intend to use later.
Run the program in:
regular mode
irregular mode
1.2 Correctness verification
Confirm output includes:
checksum
Rayleigh-like value
total runtime
Decide the tolerance rule for larger inputs.
For small inputs, use strict comparison between sequential and parallel outputs.
1.3 Baseline measurement

Use at least:

debug-size input: N=5000, nz=20000
benchmark-size input: N=500000, nz=20000000

Run each case multiple times and store median, mean, and variation.

Deliverables
results.csv with baseline rows
findings.md entry explaining the baseline behavior
checkpoints.csv entry for the sequential reference
Checkpoint
CP-001: Sequential baseline verified
Batch 2 — Measurement and verification infrastructure
Goal

Make correctness and benchmarking automatic before parallel code is added.

Tasks
2.1 Verification script

Update benchmarks/verify.py so it can:

run a binary
pass matrix size and mode
optionally pass thread count
optionally pass schedule name
compare checksum and Rayleigh values
optionally dump the final vector for small tests
2.2 Benchmark script

Create a benchmark driver that:

loops over all planned configurations
runs each configuration multiple times
stores raw outputs
writes structured rows into results.csv
2.3 Table generation

Create a script that converts CSV data into:

report/table_metrics.tex
speedup tables
efficiency tables
breakdown tables
2.4 Logging rules

Every run should log:

implementation name
input size
mode
threads or ranks
schedule name
runtime
checksum
Rayleigh
pass/fail
Deliverables
verify.py
run_benchmarks.py
generate_tables.py
results.csv
checkpoints.csv
Checkpoint
CP-002: Automatic verification and logging ready
Batch 3 — C++ threads implementation

The assignment requires a C++ threads implementation, executed on a single node, and the report must discuss work distribution strategies and irregular workload behavior.

Goal

Implement the first shared-memory parallel version and study scheduling.

Implementation sequence
3.1 Version A — static row blocks
Split the row range into contiguous chunks.
One thread handles one fixed block.
Keep the algorithm identical to the sequential baseline.
Use a barrier or equivalent synchronization only where required by the iterative structure.
3.2 Version B — NNZ-balanced static partition
Partition rows by approximately equal non-zero counts.
Document the partitioning logic.
Keep it static across epochs.
3.3 Version C — dynamic atomic counter
Implement a shared atomic row counter.
Each worker grabs a chunk of rows at runtime.
Add a tunable chunk size.
Measure the effect of chunk size on overhead and load balance.
Required analysis

For each version, collect:

runtime
speedup
efficiency
barrier waiting time
irregular vs regular behavior
epoch-by-epoch effects of row shifts

This directly addresses the project’s emphasis on workload imbalance, matrix evolution, and parallel execution behavior.

What to expect logically
Static row blocks should do well only when row costs are uniform.
NNZ-balanced static partitioning can look good at one epoch but degrade when row shifts move dense regions.
Dynamic scheduling should recover load balance because the work is assigned at runtime instead of being frozen at the start.
Deliverables
parallel_threads/iterative_SpMV_threads.cpp
parallel_threads/Makefile
threads_static.csv
threads_nnz_balanced.csv
threads_dynamic.csv
a findings.md entry for each surprising result
Checkpoints
CP-003: Static threads version
CP-004: NNZ-balanced threads version
CP-005: Dynamic threads version
Batch 4 — Threads performance study
Goal

Use the threads code to produce the key research observation for the report.

Experiments

Run at least:

1, 2, 4, 8, 10, 16, 20, 32, 40 threads
regular and irregular matrices
multiple chunk sizes for the dynamic scheduler
What to record
total runtime
speedup
parallel efficiency
barrier waiting
impact of socket boundary
impact of hyper-threading
Analysis questions to answer
Why does irregular mode scale worse under static schedules?
Why does a dynamic counter improve it?
How much of the slowdown comes from waiting at synchronization barriers?
At what thread count does NUMA pressure appear?
Does hyper-threading help or mostly saturate memory bandwidth?
Deliverables
speedup plots
efficiency plots
a concise “load imbalance” section for the report
one or more report-ready findings
Checkpoint
CP-006: Threads benchmarking complete
Batch 5 — OpenMP tasks implementation

The official statement explicitly asks for an OpenMP implementation based on tasks, and the report must analyze task granularity.

Goal

Implement task-based parallelism and study granularity.

Implementation sequence
5.1 Minimal task version
Create tasks for row chunks.
Keep task creation outside the timed region if that is part of the verification strategy.
Preserve the same iterative algorithm.
5.2 Granularity sweep

Test task sizes such as:

16 rows
32 rows
64 rows
128 rows
256 rows
512 rows
5.3 Scheduler comparison

Compare:

task-based execution
optional work-sharing version if you decide to include it
how the chosen task granularity behaves in regular and irregular modes
Required analysis
task creation overhead
scheduling overhead
load balance
effect of irregularity
sensitivity to chunk size
Deliverables
parallel_openmp/iterative_SpMV_openmp.cpp
openmp_tasks.csv
task-granularity plots
report notes for the granularity section
Checkpoint
CP-007: OpenMP task version ready
Batch 6 — Distributed MPI + OpenMP design

The assignment requires an MPI+OpenMP implementation across multiple nodes, and it explicitly says the distributed design choice is part of the project. It also requires the report to discuss communication, reductions, and redistribution costs.

Goal

Choose a distributed decomposition that is correct and analyzable.

Design decisions to make
6.1 Matrix ownership

Decide whether each MPI rank owns:

a contiguous block of rows
a logical row mapping
a redistributed block after each epoch
6.2 Evolution handling

At every epoch, decide whether you:

physically redistribute matrix rows
logically remap row ownership
update local metadata only
6.3 Communication pattern

Measure:

local computation time
communication time during iterations
global reduction time
epoch-transition cost
total runtime

These breakdowns are explicitly required by the project specification.

Deliverables
distributed_mpi/iterative_SpMV_mpi.cpp
communication and redistribution helpers
distributed benchmark logs
design note comparing possible decompositions
Checkpoint
CP-008: MPI decomposition chosen
Batch 7 — MPI + OpenMP implementation
Goal

Implement the hybrid version and validate it thoroughly.

Tasks
7.1 Hybrid execution
MPI across processes
OpenMP within each process
consistent vector exchange and normalization
correctness against the sequential baseline
7.2 Strong scaling

Fix problem size and increase nodes/processes.

7.3 Weak scaling

Increase problem size with node count.

7.4 Breakdown timing

Measure:

local SpMV time
communication time
all-reduce time
epoch update/redistribution time
total time
Required analysis
process/thread balance
communication overhead
scalability limits
interaction between MPI and OpenMP
effect of epoch transitions
Deliverables
mpi_openmp.csv
strong-scaling plots
weak-scaling plots
timing breakdown plots
Checkpoint
CP-009: Hybrid distributed version validated
Batch 8 — Research log and checkpoint discipline

This is what makes the report easy to write.

Every major change must create a checkpoint record

Each checkpoint should store:

ID
date
code version/hash
description
expected effect
correctness status
benchmark status
notable finding
Every notable observation must become a finding

Example finding format:

## F-003: Static scheduling fails on irregular matrices

Observation:
Speedup drops sharply when dense rows migrate across thread partitions after each row shift.

Evidence:
Thread benchmark CP-004 on irregular mode.

Interpretation:
Static partitioning cannot track the evolving workload, so barrier waiting dominates.
Every failed attempt must also be logged

This is often what makes the final discussion strong.

Deliverables
checkpoints.csv
findings.md
decisions.md
bugs.md
Checkpoint
CP-010: Research log discipline established
Batch 9 — Final report assembly

The report should not be written at the end from memory. It should be assembled from your logs and benchmark artifacts.

The official instructions say the report should include:

implementation strategies
task granularity analysis
MPI+OpenMP distribution strategy
correctness verification
strong and weak scalability results
performance breakdowns
discussion of results and bottlenecks.
Suggested report structure
Introduction
Sequential baseline
Experimental setup and hardware
C++ threads
OpenMP tasks
MPI + OpenMP
Correctness methodology
Performance evaluation
Findings and bottlenecks
Conclusion
What each section should contain
Introduction
problem statement
evolving sparse matrix
why irregularity matters
Experimental setup
cluster hardware
compiler
flags
run policy
correctness policy
Threads
static
NNZ-balanced
dynamic
why one schedule fails and another succeeds
OpenMP tasks
task granularity
overhead trade-off
why chosen grain is best
MPI + OpenMP
decomposition
communication model
redistribution policy
strong and weak scaling
Performance evaluation
tables and plots generated from CSV
bottleneck discussion
final conclusions
Batch 10 — Submission packaging
Deliverables
source code
Makefiles
README with exact run instructions
PDF report max 15 pages
benchmark scripts
optional logs if useful for reproducibility

The submission must include source, build instructions, a README for tests/correctness, and the PDF report.

Final packaging rules
freeze the codebase
regenerate tables and figures
rebuild the PDF
verify every reported number is consistent with CSV data
do one last correctness run for each implementation