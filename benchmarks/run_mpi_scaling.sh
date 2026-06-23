#!/bin/bash
# Script to automate Hybrid MPI + OpenMP scaling benchmarks

set -e

BINARY="./distributed_mpi/mpi_parallel"
TYPE="mpi"
COMPILER_FLAGS="-O3 -std=c++20 -Wall -Wextra -march=native -fopenmp"

echo "=== Starting Hybrid MPI + OpenMP Scaling Benchmarks ==="

# Define configurations: (ranks threads)
CONFIGS=(
    "2 2"
    "2 5"
    "2 10"
    "2 20"
    "4 2"
    "4 5"
    "4 10"
)

for config in "${CONFIGS[@]}"; do
    read -r r t <<< "$config"
    echo "========================================================"
    echo "Running Hybrid MPI: Ranks=$r, Threads per rank=$t"
    echo "========================================================"
    python3 benchmarks/verify.py \
        --binary "$BINARY" \
        --name "mpi_${r}r_${t}t" \
        --type "$TYPE" \
        --ranks "$r" \
        --threads "$t" \
        --compiler-flags "$COMPILER_FLAGS"
done

echo "=== Hybrid MPI Scaling Benchmarks Completed Successfully ==="
