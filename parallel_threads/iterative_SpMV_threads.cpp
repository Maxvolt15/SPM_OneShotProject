//
// Parallel implementation using C++ threads for the One-Shot project:
//
//   Iterative Sparse Matrix-Vector Computation on Evolving Sparse Matrices
//
// The code provides:
//   - parallel SpMV kernel with static, block-NNZ, or dynamic scheduling
//   - parallel vector normalization with shared-memory reduction
//   - circular row shift evolution
//   - correctness outputs (Rayleigh quotient, checksum)
//

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <thread>
#include <barrier>
#include <atomic>
#include <cmath>

#include "matrix_generation.hpp"
#include "utils.hpp"

// number of iterations
static constexpr std::uint32_t NUM_ITERS = 500;
// number of iterations between two matrix-evolution steps
static constexpr std::uint32_t EPOCH_LEN = 25;

// Vector operations
static double dot(const std::vector<double>& a, const std::vector<double>& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
}

static double l2_norm(const std::vector<double>& x) {
    return std::sqrt(dot(x, x));
}

static void normalize(std::vector<double>& x) {
    const double nrm = l2_norm(x);
    const double inv = 1.0 / nrm;

    for (double& v : x) {
        v *= inv;
    }
}

// Computes the epoch parameter
static std::size_t compute_shift_rows(std::size_t n) {
    std::size_t s = n / 16 + 17;
    if ((s % 2) == 0) ++s;
    s %= n;
    if (s == 0) s = 1;
    return s;
}

// SpMV kernel helper used in final sequential correctness step
static void spmv_csr_shifted_rows(const CSRMatrix& A,
                                  std::size_t row_shift,
                                  const std::vector<double>& x,
                                  std::vector<double>& y) {
    const std::size_t n = A.n;
    y.assign(n, 0.0);

    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t src_row = (i + n - row_shift) % n;

        double sum = 0.0;
        for (std::uint64_t p = A.row_ptr[src_row]; p < A.row_ptr[src_row + 1]; ++p) {
            sum += A.values[p] * x[A.col_idx[p]];
        }

        y[i] = sum;
    }
}

struct IterativeResult {
    double rayleigh             = 0.0;
    std::uint64_t checksum      = 0;
    std::size_t final_row_shift = 0;
};

static IterativeResult iterative_spmv_evolving_parallel(const CSRMatrix& A,
                                                        std::uint64_t seed,
                                                        std::size_t num_threads,
                                                        const std::string& schedule_type,
                                                        std::vector<double>* final_vector = nullptr) {
    const std::size_t n = A.n;
    const std::size_t shift_rows = compute_shift_rows(n);

    // Phase 1: sequential initialization of vector
    std::vector<double> x(n);
    std::vector<double> y(n);

    SplitMix64 rng(seed ^ 0x123456789abcdef0ULL);
    for (double& v : x) {
        v = rng.next_unit();
    }
    normalize(x);

    // Phase 2: parallel worker setup
    std::barrier<> sync_barrier(num_threads);
    std::vector<double> shared_sums(num_threads, 0.0);
    std::atomic<std::size_t> next_row{0};

    // Calculate static work ranges for normalization (regular chunking)
    std::vector<std::size_t> norm_start_rows(num_threads);
    std::vector<std::size_t> norm_end_rows(num_threads);
    std::size_t norm_chunk = (n + num_threads - 1) / num_threads;
    for (std::size_t t = 0; t < num_threads; ++t) {
        norm_start_rows[t] = t * norm_chunk;
        norm_end_rows[t] = std::min(n, (t + 1) * norm_chunk);
    }

    // Calculate work ranges for SpMV (Static scheduling)
    std::vector<std::size_t> spmv_start_rows(num_threads, 0);
    std::vector<std::size_t> spmv_end_rows(num_threads, 0);

    if (schedule_type == "static") {
        std::size_t spmv_chunk = (n + num_threads - 1) / num_threads;
        for (std::size_t t = 0; t < num_threads; ++t) {
            spmv_start_rows[t] = t * spmv_chunk;
            spmv_end_rows[t] = std::min(n, (t + 1) * spmv_chunk);
        }
    } else if (schedule_type == "nnz") {
        std::uint64_t total_nnz = A.row_ptr[n];
        std::uint64_t target_nnz_per_thread = total_nnz / num_threads;
        
        std::size_t current_thread = 0;
        spmv_start_rows[0] = 0;
        std::uint64_t accumulated_nnz = 0;
        
        for (std::size_t r = 0; r < n; ++r) {
            std::uint64_t row_nnz = A.row_ptr[r + 1] - A.row_ptr[r];
            accumulated_nnz += row_nnz;
            
            if (accumulated_nnz >= target_nnz_per_thread * (current_thread + 1) && current_thread + 1 < num_threads) {
                spmv_end_rows[current_thread] = r + 1;
                current_thread++;
                spmv_start_rows[current_thread] = r + 1;
            }
        }
        spmv_end_rows[num_threads - 1] = n;
    }

    // Double buffering pointers
    double* current_x = x.data();
    double* current_y = y.data();
    std::size_t final_row_shift = 0;

    auto worker = [&](std::size_t thread_id) {
        std::size_t row_shift = 0;
        double* local_x = current_x;
        double* local_y = current_y;

        std::size_t spmv_start = spmv_start_rows[thread_id];
        std::size_t spmv_end = spmv_end_rows[thread_id];
        std::size_t norm_start = norm_start_rows[thread_id];
        std::size_t norm_end = norm_end_rows[thread_id];

        for (std::uint32_t iter = 0; iter < NUM_ITERS; ++iter) {
            // Update row shift at epoch boundaries
            if (iter > 0 && (iter % EPOCH_LEN) == 0) {
                row_shift = (row_shift + shift_rows) % n;
            }

            // Thread 0 resets the atomic dynamic counter
            if (thread_id == 0 && schedule_type == "dynamic") {
                next_row.store(0, std::memory_order_relaxed);
            }

            // Sync before SpMV begins
            sync_barrier.arrive_and_wait();

            // Run SpMV computation
            if (schedule_type == "dynamic") {
                const std::size_t chunk_size = 64;
                while (true) {
                    std::size_t r = next_row.fetch_add(chunk_size, std::memory_order_relaxed);
                    if (r >= n) break;
                    std::size_t limit = std::min(n, r + chunk_size);
                    for (std::size_t i = r; i < limit; ++i) {
                        std::size_t src_row = (i + n - row_shift) % n;
                        const std::uint64_t r_start = A.row_ptr[src_row];
                        const std::uint64_t r_end = A.row_ptr[src_row + 1];
                        double sum = 0.0;
                        #pragma GCC ivdep
                        for (std::uint64_t p = r_start; p < r_end; ++p) {
                            sum += A.values[p] * local_x[A.col_idx[p]];
                        }
                        local_y[i] = sum;
                    }
                }
            } else {
                for (std::size_t i = spmv_start; i < spmv_end; ++i) {
                    std::size_t src_row = (i + n - row_shift) % n;
                    const std::uint64_t r_start = A.row_ptr[src_row];
                    const std::uint64_t r_end = A.row_ptr[src_row + 1];
                    double sum = 0.0;
                    #pragma GCC ivdep
                    for (std::uint64_t p = r_start; p < r_end; ++p) {
                        sum += A.values[p] * local_x[A.col_idx[p]];
                    }
                    local_y[i] = sum;
                }
            }

            // Sync after SpMV phase
            sync_barrier.arrive_and_wait();

            // Start normalization (L2 norm reduction)
            double local_sum = 0.0;
            for (std::size_t i = norm_start; i < norm_end; ++i) {
                local_sum += local_y[i] * local_y[i];
            }
            shared_sums[thread_id] = local_sum;

            // Sync local sums
            sync_barrier.arrive_and_wait();

            // Sum global sum
            double global_sum = 0.0;
            for (std::size_t t = 0; t < num_threads; ++t) {
                global_sum += shared_sums[t];
            }
            double inv_norm = 1.0 / std::sqrt(global_sum);

            // Scale y elements
            for (std::size_t i = norm_start; i < norm_end; ++i) {
                local_y[i] *= inv_norm;
            }

            // Sync scaling before double-buffer swap
            sync_barrier.arrive_and_wait();

            std::swap(local_x, local_y);

            if (thread_id == 0) {
                final_row_shift = row_shift;
            }
        }
    };

    // Spawn threads
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (std::size_t t = 0; t < num_threads; ++t) {
        threads.emplace_back(worker, t);
    }

    // Join threads
    for (auto& th : threads) {
        th.join();
    }

    // Since NUM_ITERS (500) is even, the final active vector is x.
    // Check correctness:
    std::vector<double> final_y(n);
    spmv_csr_shifted_rows(A, final_row_shift, x, final_y);
    const double rayleigh = dot(x, final_y);
    const std::uint64_t checksum = checksum_vector(x);

    if (final_vector != nullptr) {
        *final_vector = std::move(x);
    }

    return IterativeResult{
        .rayleigh = rayleigh,
        .checksum = checksum,
        .final_row_shift = final_row_shift
    };
}

static void usage_threads(const char* prog) {
    std::cerr
        << "Usage:\n"
        << "  " << prog << " -n N -nz K -m regular|irregular [-s seed] [-t threads] [--schedule static|dynamic|nnz] [--dump-vector FILE]\n\n"
        << "Parameters:\n"
        << "  -n   Matrix size, NxN\n"
        << "  -nz  Total number of nonzeros\n"
        << "  -m   Matrix mode: regular or irregular\n"
        << "  -s   Optional seed, default 111\n"
        << "  -t   Optional thread count, default 4\n"
        << "  --schedule   Optional scheduling type (static|dynamic|nnz), default defaults based on mode\n"
        << "  --dump-vector FILE\n"
        << "       Optional output file for the final normalized vector\n";
}

int main(int argc, char** argv) {
    std::uint64_t n64  = 0;
    std::uint64_t nz   = 0;
    std::uint64_t seed = 111;
    std::uint64_t num_threads = 4;
    std::string mode;
    std::string schedule_type = "default";
    std::string dump_vector_path;

    if (!read_arg_u64(argc, argv, "-n", n64) ||
        !read_arg_u64(argc, argv, "-nz", nz) ||
        !read_arg_str(argc, argv, "-m", mode)) {
        usage_threads(argv[0]);
        return 1;
    }

    (void)read_arg_u64(argc, argv, "-s", seed);
    (void)read_arg_u64(argc, argv, "-t", num_threads);
    (void)read_arg_str(argc, argv, "--schedule", schedule_type);
    (void)read_arg_str(argc, argv, "--dump-vector", dump_vector_path);

    const std::size_t n = static_cast<std::size_t>(n64);

    if (schedule_type == "default") {
        if (mode == "regular") {
            schedule_type = "static";
        } else {
            schedule_type = "dynamic"; // Dynamic scheduling is much faster for evolving irregular matrices
        }
    }

    if (schedule_type != "static" && schedule_type != "dynamic" && schedule_type != "nnz") {
        std::cerr << "Error: Unknown schedule type: " << schedule_type << "\n";
        return 1;
    }

    std::cout << "SPARSE_ITERATION_THREADS\n";
    std::cout << "threads=" << num_threads << "  schedule=" << schedule_type << "\n";

    try {
        const auto tg0 = std::chrono::steady_clock::now();
        const GeneratedMatrix G = generate_matrix(n, nz, seed, mode);
        const auto tg1 = std::chrono::steady_clock::now();
        const double generation_sec = std::chrono::duration<double>(tg1 - tg0).count();

        print_matrix_stats(G);
        std::cout << "generation_time_sec=" << generation_sec << "\n\n";

        std::vector<double>  final_vector;
        std::vector<double>* final_vector_out = dump_vector_path.empty() ? nullptr : &final_vector;

        const auto tc0 = std::chrono::steady_clock::now();
        const IterativeResult result = iterative_spmv_evolving_parallel(G.A, seed, num_threads, schedule_type, final_vector_out);
        const auto tc1 = std::chrono::steady_clock::now();
        const double computation_sec = std::chrono::duration<double>(tc1 - tc0).count();

        std::cout << std::setprecision(15);
        std::cout << "rayleigh=" << result.rayleigh << "\n";
        std::cout << "checksum=0x" << std::hex << result.checksum << std::dec << "\n";

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Time (sec) = " << computation_sec << "\n";

        if (!dump_vector_path.empty()) {
            dump_vector(dump_vector_path, final_vector);
            std::cout << "vector_dump=" << dump_vector_path << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
