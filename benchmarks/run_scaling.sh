#!/bin/bash
# Script to automate scaling benchmarks across multiple thread counts

set -e

BINARY="./parallel_threads/threads_parallel"
TYPE="threads"
SCHED="dynamic"
COMPILER_FLAGS="-O3 -std=c++20 -Wall -Wextra -march=native -pthread"

echo "=== Starting Scaling Benchmarks (Dynamic Schedule) ==="

for t in 2 8 10 20 40; do
    echo "============================================"
    echo "Running benchmark with Thread Count: $t"
    echo "============================================"
    python3 benchmarks/verify.py \
        --binary "$BINARY" \
        --name "threads_${t}_dynamic" \
        --type "$TYPE" \
        --threads "$t" \
        --sched-policy "$SCHED" \
        --compiler-flags "$COMPILER_FLAGS"
done

echo "=== Scaling Benchmarks Completed Successfully ==="
