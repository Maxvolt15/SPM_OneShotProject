#!/bin/bash
# Script to automate OpenMP Tasks scaling benchmarks and granularity sweeps

set -e

BINARY="./parallel_openmp/omp_parallel"
TYPE="openmp"
COMPILER_FLAGS="-O3 -std=c++20 -Wall -Wextra -march=native -fopenmp"

echo "=== Starting OpenMP Scaling Benchmarks (Chunk Size 1024) ==="

for t in 2 8 10 20 40; do
    echo "============================================"
    echo "Running OpenMP benchmark with Thread Count: $t, Chunk: 1024"
    echo "============================================"
    python3 benchmarks/verify.py \
        --binary "$BINARY" \
        --name "openmp_${t}_chunk1024" \
        --type "$TYPE" \
        --threads "$t" \
        --chunk 1024 \
        --compiler-flags "$COMPILER_FLAGS"
done

echo "=== Starting OpenMP Granularity Sweep (4 Threads) ==="

for chunk in 256 4096; do
    echo "============================================"
    echo "Running OpenMP benchmark with Thread Count: 4, Chunk: $chunk"
    echo "============================================"
    python3 benchmarks/verify.py \
        --binary "$BINARY" \
        --name "openmp_4_chunk${chunk}" \
        --type "$TYPE" \
        --threads 4 \
        --chunk "$chunk" \
        --compiler-flags "$COMPILER_FLAGS"
done

echo "=== OpenMP Benchmarks Completed Successfully ==="
