//
// Hybrid MPI + OpenMP implementation for the One-Shot project:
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
#include <mpi.h>

#include "matrix_generation.hpp"
#include "utils.hpp"

// number of iterations
static constexpr std::uint32_t NUM_ITERS = 500;
// number of iterations between two matrix-evolution steps
static constexpr std::uint32_t EPOCH_LEN = 25;

// Helper to determine rank owner of a logical row index
static int get_rank_owner(std::size_t idx, std::size_t n, int num_ranks) {
    std::size_t base = n / num_ranks;
    std::size_t rem = n % num_ranks;
    std::size_t threshold = rem * (base + 1);
    if (idx < threshold) {
        return static_cast<int>(idx / (base + 1));
    } else {
        return static_cast<int>(rem + (idx - threshold) / base);
    }
}

// Helper to get row range owned by a rank
static void get_rank_range(int r, std::size_t n, int num_ranks, std::size_t& start, std::size_t& end) {
    std::size_t base = n / num_ranks;
    std::size_t rem = n % num_ranks;
    if (static_cast<std::size_t>(r) < rem) {
        start = r * (base + 1);
        end = start + base + 1;
    } else {
        start = rem * (base + 1) + (r - rem) * base;
        end = start + base;
    }
}

// Vector operations
static double dot(const std::vector<double>& a, const std::vector<double>& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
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

static void usage_mpi(const char* prog) {
    std::cerr
        << "Usage:\n"
        << "  " << prog << " -n N -nz K -m regular|irregular [-s seed] [-t threads] [--dump-vector FILE]\n\n"
        << "Parameters:\n"
        << "  -n   Matrix size, NxN\n"
        << "  -nz  Total number of nonzeros\n"
        << "  -m   Matrix mode: regular or irregular\n"
        << "  -s   Optional seed, default 111\n"
        << "  -t   Optional thread count per rank, default 4\n"
        << "  --dump-vector FILE\n"
        << "       Optional output file for the final normalized vector\n";
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int rank, num_ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);

    std::uint64_t n64  = 0;
    std::uint64_t nz   = 0;
    std::uint64_t seed = 111;
    std::uint64_t num_threads = 4;
    std::string mode;
    std::string dump_vector_path;

    if (!read_arg_u64(argc, argv, "-n", n64) ||
        !read_arg_u64(argc, argv, "-nz", nz) ||
        !read_arg_str(argc, argv, "-m", mode)) {
        if (rank == 0) usage_mpi(argv[0]);
        MPI_Finalize();
        return 1;
    }

    (void)read_arg_u64(argc, argv, "-s", seed);
    (void)read_arg_u64(argc, argv, "-t", num_threads);
    (void)read_arg_str(argc, argv, "--dump-vector", dump_vector_path);

    const std::size_t n = static_cast<std::size_t>(n64);

    if (rank == 0) {
        std::cout << "SPARSE_ITERATION_MPI_HYBRID\n";
        std::cout << "ranks=" << num_ranks << "  threads_per_rank=" << num_threads << "\n";
    }

    omp_set_num_threads(static_cast<int>(num_threads));

    try {
        const auto tg0 = std::chrono::steady_clock::now();
        // Determine local row range
        std::size_t start_row, end_row;
        get_rank_range(rank, n, num_ranks, start_row, end_row);
        const std::size_t local_rows_count = end_row - start_row;

        // Generate matrix pattern details
        // To build the local matrix in memory on each rank:
        const std::vector<std::uint32_t> nnz_per_row = make_nnz_pattern(n, nz, mode);

        CSRMatrix A_local;
        A_local.n = n;
        A_local.row_ptr.resize(local_rows_count + 1, 0);

        std::uint64_t local_prefix = 0;
        for (std::size_t i = 0; i < local_rows_count; ++i) {
            A_local.row_ptr[i] = local_prefix;
            local_prefix += nnz_per_row[start_row + i];
        }
        A_local.row_ptr[local_rows_count] = local_prefix;
        const std::size_t local_nnz = local_prefix;

        A_local.col_idx.resize(local_nnz);
        A_local.values.resize(local_nnz);

        // Generate matrix rows locally
        #pragma omp parallel for schedule(static)
        for (std::size_t i = start_row; i < end_row; ++i) {
            std::size_t local_idx = i - start_row;
            const std::uint64_t begin = A_local.row_ptr[local_idx];
            const std::uint64_t end = A_local.row_ptr[local_idx + 1];
            const std::uint64_t row_nnz = end - begin;

            SplitMix64 rng(seed ^ SplitMix64::mix(i + 1));

            A_local.col_idx[begin] = static_cast<std::uint32_t>(i);
            A_local.values[begin] = 1.0 + 0.1 + 0.9 * rng.next_unit();

            if (row_nnz > 1) {
                const std::uint64_t start = rng.next_u64() % n;
                const std::uint64_t stride = make_coprime_stride(rng.next_u64(), n);

                std::uint64_t filled = 1;
                std::uint64_t pos = start;

                while (filled < row_nnz) {
                    const std::uint32_t col = static_cast<std::uint32_t>(pos);
                    if (col != i) {
                        const std::uint64_t idx = begin + filled;
                        A_local.col_idx[idx] = col;
                        A_local.values[idx] = 0.1 + 0.9 * rng.next_unit();
                        ++filled;
                    }
                    pos += stride;
                    if (pos >= n) pos %= n;
                }
            }

            double row_norm2 = 0.0;
            for (std::uint64_t p = begin; p < end; ++p) {
                row_norm2 += A_local.values[p] * A_local.values[p];
            }
            const double inv = 1.0 / std::sqrt(row_norm2);
            for (std::uint64_t p = begin; p < end; ++p) {
                A_local.values[p] *= inv;
            }
        }

        const auto tg1 = std::chrono::steady_clock::now();
        const double generation_sec = std::chrono::duration<double>(tg1 - tg0).count();

        // Print stats only on rank 0
        if (rank == 0) {
            // Generate full matrix statistics for output compatibility
            std::uint32_t min_row_nnz = std::numeric_limits<std::uint32_t>::max();
            std::uint32_t max_row_nnz = 0;
            for (std::uint32_t val : nnz_per_row) {
                min_row_nnz = std::min(min_row_nnz, val);
                max_row_nnz = std::max(max_row_nnz, val);
            }
            std::cout << "rows=" << n << "  ";
            std::cout << "total_nnz=" << nz << "  ";
            std::cout << "min_nnz_per_row=" << min_row_nnz << "  ";
            std::cout << "max_nnz_per_row=" << max_row_nnz << "  ";
            std::cout << std::fixed << std::setprecision(3);
            std::cout << "avg_nnz_per_row=" << static_cast<double>(nz) / static_cast<double>(n) << "\n";
            std::cout << "generation_time_sec=" << generation_sec << "\n\n";
        }

        // Phase 3: Timed Iterative Loops
        const auto tc0 = std::chrono::steady_clock::now();

        const std::size_t shift_rows = compute_shift_rows(n);

        // Vector segment initialization
        std::vector<double> x_local(local_rows_count);
        std::vector<double> y_local(local_rows_count);

        SplitMix64 rng(seed ^ 0x123456789abcdef0ULL);
        for (std::size_t i = 0; i < start_row; ++i) {
            rng.next_unit();
        }
        for (std::size_t i = 0; i < local_rows_count; ++i) {
            x_local[i] = rng.next_unit();
        }

        // Global normalization of initial vector
        double local_sum = 0.0;
        #pragma omp parallel for reduction(+:local_sum)
        for (std::size_t i = 0; i < local_rows_count; ++i) {
            local_sum += x_local[i] * x_local[i];
        }
        double global_sum = 0.0;
        MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        double inv_norm = 1.0 / std::sqrt(global_sum);
        #pragma omp parallel for
        for (std::size_t i = 0; i < local_rows_count; ++i) {
            x_local[i] *= inv_norm;
        }

        // Precompute Gatherv parameters for vector reconstruction
        std::vector<int> mpi_counts(num_ranks);
        std::vector<int> mpi_displs(num_ranks);
        for (int r = 0; r < num_ranks; ++r) {
            std::size_t r_start, r_end;
            get_rank_range(r, n, num_ranks, r_start, r_end);
            mpi_counts[r] = r_end - r_start;
            mpi_displs[r] = r_start;
        }

        // Allocations for SpMV loop
        std::vector<double> x_global(n);
        std::vector<double> y_temp(local_rows_count);
        std::size_t row_shift = 0;

        // Buffers for Alltoallv redistribution
        std::vector<int> send_counts(num_ranks, 0);
        std::vector<int> send_displs(num_ranks, 0);
        std::vector<int> recv_counts(num_ranks, 0);
        std::vector<int> recv_displs(num_ranks, 0);

        std::vector<double> send_buf(local_rows_count);
        std::vector<double> recv_buf(local_rows_count);

        for (std::uint32_t iter = 0; iter < NUM_ITERS; ++iter) {
            // Update row shift
            if (iter > 0 && (iter % EPOCH_LEN) == 0) {
                row_shift = (row_shift + shift_rows) % n;
            }

            // 1. All-gather current vector x from all ranks
            MPI_Allgatherv(x_local.data(), local_rows_count, MPI_DOUBLE,
                           x_global.data(), mpi_counts.data(), mpi_displs.data(), MPI_DOUBLE,
                           MPI_COMM_WORLD);

            // 2. Local SpMV computation
            #pragma omp parallel for schedule(dynamic, 64)
            for (std::size_t idx = 0; idx < local_rows_count; ++idx) {
                double sum = 0.0;
                for (std::uint64_t p = A_local.row_ptr[idx]; p < A_local.row_ptr[idx + 1]; ++p) {
                    sum += A_local.values[p] * x_global[A_local.col_idx[p]];
                }
                y_temp[idx] = sum;
            }

            // 3. Output redistribution based on row_shift circular mapping
            std::fill(send_counts.begin(), send_counts.end(), 0);
            for (std::size_t local_r = 0; local_r < local_rows_count; ++local_r) {
                std::size_t p = start_row + local_r;
                std::size_t i = (p + row_shift) % n;
                int dest = get_rank_owner(i, n, num_ranks);
                send_counts[dest]++;
            }

            send_displs[0] = 0;
            for (int r = 1; r < num_ranks; ++r) {
                send_displs[r] = send_displs[r - 1] + send_counts[r - 1];
            }

            std::vector<int> offset = send_displs;
            for (std::size_t local_r = 0; local_r < local_rows_count; ++local_r) {
                std::size_t p = start_row + local_r;
                std::size_t i = (p + row_shift) % n;
                int dest = get_rank_owner(i, n, num_ranks);
                send_buf[offset[dest]++] = y_temp[local_r];
            }

            // Determine receive counts
            std::fill(recv_counts.begin(), recv_counts.end(), 0);
            for (std::size_t i = start_row; i < end_row; ++i) {
                std::size_t src_row = (i + n - row_shift) % n;
                int src_rank = get_rank_owner(src_row, n, num_ranks);
                recv_counts[src_rank]++;
            }

            recv_displs[0] = 0;
            for (int r = 1; r < num_ranks; ++r) {
                recv_displs[r] = recv_displs[r - 1] + recv_counts[r - 1];
            }

            // Communicate elements to their proper logical row owner rank
            MPI_Alltoallv(send_buf.data(), send_counts.data(), send_displs.data(), MPI_DOUBLE,
                          recv_buf.data(), recv_counts.data(), recv_displs.data(), MPI_DOUBLE,
                          MPI_COMM_WORLD);

            // Unpack recv buffer (sequential unpack is safest and fast)
            std::vector<int> recv_offset = recv_displs;
            // Sequential unpack is safest and fast
            for (std::size_t i = start_row; i < end_row; ++i) {
                std::size_t src_row = (i + n - row_shift) % n;
                int src_rank = get_rank_owner(src_row, n, num_ranks);
                y_local[i - start_row] = recv_buf[recv_offset[src_rank]++];
            }

            // 4. Parallel normalization (local reduce + global all-reduce)
            local_sum = 0.0;
            #pragma omp parallel for reduction(+:local_sum)
            for (std::size_t i = 0; i < local_rows_count; ++i) {
                local_sum += y_local[i] * y_local[i];
            }
            MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            inv_norm = 1.0 / std::sqrt(global_sum);

            #pragma omp parallel for
            for (std::size_t i = 0; i < local_rows_count; ++i) {
                y_local[i] *= inv_norm;
            }

            // Swap vectors for the next iteration
            x_local.swap(y_local);
        }

        const auto tc1 = std::chrono::steady_clock::now();
        const double computation_sec = std::chrono::duration<double>(tc1 - tc0).count();

        // Phase 4: Final verification and diagnostics
        // Root rank gathers the final vector x from all ranks to compute checksum & Rayleigh
        MPI_Gatherv(x_local.data(), local_rows_count, MPI_DOUBLE,
                    x_global.data(), mpi_counts.data(), mpi_displs.data(), MPI_DOUBLE,
                    0, MPI_COMM_WORLD);

        if (rank == 0) {
            // Generate full matrix A on root for sequential verification checks
            const GeneratedMatrix G = generate_matrix(n, nz, seed, mode);
            std::vector<double> y_global(n);
            spmv_csr_shifted_rows(G.A, row_shift, x_global, y_global);
            const double rayleigh = dot(x_global, y_global);
            const std::uint64_t checksum = checksum_vector(x_global);

            std::cout << std::setprecision(15);
            std::cout << "rayleigh=" << rayleigh << "\n";
            std::cout << "checksum=0x" << std::hex << checksum << std::dec << "\n";

            std::cout << std::fixed << std::setprecision(6);
            std::cout << "Time (sec) = " << computation_sec << "\n";

            if (!dump_vector_path.empty()) {
                dump_vector(dump_vector_path, x_global);
                std::cout << "vector_dump=" << dump_vector_path << "\n";
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error on rank " << rank << ": " << e.what() << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }

    MPI_Finalize();
    return 0;
}
