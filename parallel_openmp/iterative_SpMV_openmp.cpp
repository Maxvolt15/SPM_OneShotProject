//
// Parallel implementation using OpenMP tasks for the One-Shot project:
//
//   Iterative Sparse Matrix-Vector Computation on Evolving Sparse Matrices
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
#include <cmath>
#include <omp.h>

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

static IterativeResult iterative_spmv_evolving_openmp(const CSRMatrix& A,
                                                      std::uint64_t seed,
                                                      std::size_t num_threads,
                                                      std::size_t chunk_size,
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

    // Shared pointer states and reduction variables
    double* current_x = x.data();
    double* current_y = y.data();
    double global_sum = 0.0;
    double inv_norm = 0.0;
    std::size_t final_row_shift = 0;

    // Set threads
    omp_set_num_threads(static_cast<int>(num_threads));

    // Phase 2: parallel worker setup with persistent parallel region
    #pragma omp parallel shared(current_x, current_y, global_sum, inv_norm, final_row_shift, A)
    {
        std::size_t row_shift = 0;

        for (std::uint32_t iter = 0; iter < NUM_ITERS; ++iter) {
            // Update row shift locally for all threads at epoch boundaries
            if (iter > 0 && (iter % EPOCH_LEN) == 0) {
                row_shift = (row_shift + shift_rows) % n;
            }

            // Thread 0 resets reduction variable
            #pragma omp single
            {
                global_sum = 0.0;
            } // Implicit barrier here ensures all threads see updated global_sum = 0.0

            // Spawn tasks for SpMV chunks
            #pragma omp single nowait
            {
                for (std::size_t i = 0; i < n; i += chunk_size) {
                    std::size_t limit = std::min(n, i + chunk_size);
                    #pragma omp task firstprivate(i, limit, row_shift) shared(A, current_x, current_y)
                    {
                        for (std::size_t r = i; r < limit; ++r) {
                            std::size_t src_row = (r + n - row_shift) % n;
                            const std::uint64_t r_start = A.row_ptr[src_row];
                            const std::uint64_t r_end = A.row_ptr[src_row + 1];
                            double sum = 0.0;
                            #pragma GCC ivdep
                            for (std::uint64_t p = r_start; p < r_end; ++p) {
                                sum += A.values[p] * current_x[A.col_idx[p]];
                            }
                            current_y[r] = sum;
                        }
                    }
                }
            }
            // Barrier: Wait for all SpMV tasks to complete
            #pragma omp barrier

            // Spawn tasks for L2 norm reduction
            #pragma omp single nowait
            {
                for (std::size_t i = 0; i < n; i += chunk_size) {
                    std::size_t limit = std::min(n, i + chunk_size);
                    #pragma omp task firstprivate(i, limit) shared(current_y, global_sum)
                    {
                        double local_sum = 0.0;
                        for (std::size_t r = i; r < limit; ++r) {
                            local_sum += current_y[r] * current_y[r];
                        }
                        #pragma omp atomic
                        global_sum += local_sum;
                    }
                }
            }
            // Barrier: Wait for reduction tasks to complete
            #pragma omp barrier

            // Calculate inverse norm
            #pragma omp single
            {
                inv_norm = 1.0 / std::sqrt(global_sum);
            } // Implicit barrier makes inv_norm visible to all threads

            // Scale vector elements in chunks
            #pragma omp single nowait
            {
                for (std::size_t i = 0; i < n; i += chunk_size) {
                    std::size_t limit = std::min(n, i + chunk_size);
                    #pragma omp task firstprivate(i, limit) shared(current_y, inv_norm)
                    {
                        for (std::size_t r = i; r < limit; ++r) {
                            current_y[r] *= inv_norm;
                        }
                    }
                }
            }
            // Barrier: Wait for scaling tasks to complete
            #pragma omp barrier

            // Swap pointers for double buffering
            #pragma omp single
            {
                std::swap(current_x, current_y);
                if (iter == NUM_ITERS - 1) {
                    final_row_shift = row_shift;
                }
            } // Implicit barrier synchronizes all threads before the next iteration
        }
    }

    // Since NUM_ITERS (500) is even, the final active vector is x.
    // Check correctness sequentially:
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

static void usage_openmp(const char* prog) {
    std::cerr
        << "Usage:\n"
        << "  " << prog << " -n N -nz K -m regular|irregular [-s seed] [-t threads] [--chunk size] [--dump-vector FILE]\n\n"
        << "Parameters:\n"
        << "  -n   Matrix size, NxN\n"
        << "  -nz  Total number of nonzeros\n"
        << "  -m   Matrix mode: regular or irregular\n"
        << "  -s   Optional seed, default 111\n"
        << "  -t   Optional thread count, default 4\n"
        << "  --chunk      Optional task chunk size, default 1024\n"
        << "  --dump-vector FILE\n"
        << "       Optional output file for the final normalized vector\n";
}

int main(int argc, char** argv) {
    std::uint64_t n64  = 0;
    std::uint64_t nz   = 0;
    std::uint64_t seed = 111;
    std::uint64_t num_threads = 4;
    std::uint64_t chunk_size = 1024;
    std::string mode;
    std::string dump_vector_path;

    if (!read_arg_u64(argc, argv, "-n", n64) ||
        !read_arg_u64(argc, argv, "-nz", nz) ||
        !read_arg_str(argc, argv, "-m", mode)) {
        usage_openmp(argv[0]);
        return 1;
    }

    (void)read_arg_u64(argc, argv, "-s", seed);
    (void)read_arg_u64(argc, argv, "-t", num_threads);
    (void)read_arg_u64(argc, argv, "--chunk", chunk_size);
    (void)read_arg_str(argc, argv, "--dump-vector", dump_vector_path);

    const std::size_t n = static_cast<std::size_t>(n64);

    std::cout << "SPARSE_ITERATION_OPENMP_TASKS\n";
    std::cout << "threads=" << num_threads << "  chunk_size=" << chunk_size << "\n";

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
        const IterativeResult result = iterative_spmv_evolving_openmp(G.A, seed, num_threads, chunk_size, final_vector_out);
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
