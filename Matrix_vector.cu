#include <cublas_v2.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#define BLOCK_SIZE 256

// ── Kernel: one thread per row ────────────────────────────────────────────────
// Each thread owns one output element y[row] and iterates over all N columns.
// No race conditions: each row is written by exactly one thread.
__global__ void matvec_kernel(int M, int N,
                               const float* __restrict__ A,
                               const float* __restrict__ x,
                               float*       __restrict__ y)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float sum = 0.f;
        for (int col = 0; col < N; ++col)
            sum += A[row + M * col] * x[col];
        y[row] = sum;
    }
}

// ── Helpers ───────────────────────────────────────────────────────────────────

// Toeplitz matrix: A[row, col] = |row - col| + 1  (column-major)
// Easy to verify; not constant-valued, so indexing bugs surface.
void init_toeplitz(float* A, int M, int N) {
    for (int col = 0; col < N; ++col)
        for (int row = 0; row < M; ++row)
            A[row + M * col] = (float)(std::abs(row - col) + 1) / N;
}

// x[i] = i + 1
void init_x(float* x, int N) {
    for (int i = 0; i < N; ++i)
        x[i] = (float)(i + 1) / N;
}

// CPU reference (column-major)
void cpu_matvec(const float* A, const float* x, float* y, int M, int N) {
    for (int row = 0; row < M; ++row) {
        y[row] = 0.f;
        for (int col = 0; col < N; ++col)
            y[row] += A[row + M * col] * x[col];
    }
}

float max_error(const float* ref, const float* got, int n) {
    float err = 0.f;
    for (int i = 0; i < n; ++i)
        err = std::fmax(err, std::fabs(ref[i] - got[i]));
    return err;
}

// ── Benchmark: custom kernel ──────────────────────────────────────────────────

void benchmark_matvec(int M, int N, int n_repeat, bool do_verify) {
    // Host memory
    float* h_A   = new float[M * N];
    float* h_x   = new float[N];
    float* h_y   = new float[M];
    float* h_ref = new float[M];

    init_toeplitz(h_A, M, N);
    init_x(h_x, N);
    if (do_verify)
        cpu_matvec(h_A, h_x, h_ref, M, N);

    // Device memory
    float *d_A, *d_x, *d_y;
    cudaMalloc(&d_A, M * N * sizeof(float));
    cudaMalloc(&d_x,     N * sizeof(float));
    cudaMalloc(&d_y,     M * sizeof(float));

    cudaMemcpy(d_A, h_A, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x,     N * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(BLOCK_SIZE);
    dim3 grid((M + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // Warmup
    matvec_kernel<<<grid, block>>>(M, N, d_A, d_x, d_y);
    cudaDeviceSynchronize();

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double best_ms = 1e10, total_ms = 0.0;
    const int n_tests = 10;

    for (int t = 0; t < n_tests; ++t) {
        cudaEventRecord(start);
        for (int r = 0; r < n_repeat; ++r)
            matvec_kernel<<<grid, block>>>(M, N, d_A, d_x, d_y);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.f;
        cudaEventElapsedTime(&ms, start, stop);
        double avg = ms / n_repeat;
        best_ms   = std::fmin(best_ms, avg);
        total_ms += avg;
    }

    double avg_ms = total_ms / n_tests;
    // Bytes: read A + read x + write y
    double bytes = (double)M * N * sizeof(float)
                 + (double)N     * sizeof(float)
                 + (double)M     * sizeof(float);
    double bw_GB_s = bytes / (best_ms / 1000.0) / 1e9;

    // Verify on first run only
    if (do_verify) {
        cudaMemcpy(h_y, d_y, M * sizeof(float), cudaMemcpyDeviceToHost);
        float err = max_error(h_ref, h_y, M);
        std::cout << "  Validation (M=" << M << ",N=" << N << "): "
                  << (err < 1e-3f ? "PASSED" : "FAILED")
                  << "  max_err=" << err << "\n";
    }

    std::cout << "M=" << std::setw(6) << M
              << " N=" << std::setw(6) << N
              << "  best=" << std::setw(8) << best_ms << " ms"
              << "  avg="  << std::setw(8) << avg_ms  << " ms"
              << "  BW="   << std::setw(8) << bw_GB_s << " GB/s"
              << "  [custom, blocks=" << grid.x << "]\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A); cudaFree(d_x); cudaFree(d_y);
    delete[] h_A; delete[] h_x; delete[] h_y; delete[] h_ref;
}

// ── Benchmark: cuBLAS ─────────────────────────────────────────────────────────

void benchmark_cublas(cublasHandle_t handle, int M, int N, int n_repeat) {
    float* h_A = new float[M * N];
    float* h_x = new float[N];

    init_toeplitz(h_A, M, N);
    init_x(h_x, N);

    float *d_A, *d_x, *d_y;
    cudaMalloc(&d_A, M * N * sizeof(float));
    cudaMalloc(&d_x,     N * sizeof(float));
    cudaMalloc(&d_y,     M * sizeof(float));

    cudaMemcpy(d_A, h_A, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x,     N * sizeof(float), cudaMemcpyHostToDevice);

    float alpha = 1.f, beta = 0.f;

    // Warmup
    cublasSgemv(handle, CUBLAS_OP_N, M, N,
                &alpha, d_A, M, d_x, 1, &beta, d_y, 1);
    cudaDeviceSynchronize();

    // Timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double best_ms = 1e10, total_ms = 0.0;
    const int n_tests = 10;

    for (int t = 0; t < n_tests; ++t) {
        cudaEventRecord(start);
        for (int r = 0; r < n_repeat; ++r)
            cublasSgemv(handle, CUBLAS_OP_N, M, N,
                        &alpha, d_A, M, d_x, 1, &beta, d_y, 1);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.f;
        cudaEventElapsedTime(&ms, start, stop);
        double avg = ms / n_repeat;
        best_ms   = std::fmin(best_ms, avg);
        total_ms += avg;
    }

    double avg_ms = total_ms / n_tests;
    double bytes  = (double)M * N * sizeof(float)
                  + (double)N     * sizeof(float)
                  + (double)M     * sizeof(float);
    double bw_GB_s = bytes / (best_ms / 1000.0) / 1e9;

    std::cout << "M=" << std::setw(6) << M
              << " N=" << std::setw(6) << N
              << "  best=" << std::setw(8) << best_ms << " ms"
              << "  avg="  << std::setw(8) << avg_ms  << " ms"
              << "  BW="   << std::setw(8) << bw_GB_s << " GB/s"
              << "  [cuBLAS]\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A); cudaFree(d_x); cudaFree(d_y);
    delete[] h_A; delete[] h_x;
}

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    int N_min  = 100;
    int N_max  = 10000;
    int repeat = 50;
    int mode   = 0;   // 0=square sweep, 1=fixed N=10000 vary M, 2=fixed M=16384 vary N

    for (int l = 1; l < argc; l += 2) {
        std::string opt = argv[l];
        if      (opt == "-min")    N_min  = std::stoi(argv[l+1]);
        else if (opt == "-max")    N_max  = std::stoi(argv[l+1]);
        else if (opt == "-repeat") repeat = std::stoi(argv[l+1]);
        else if (opt == "-mode")   mode   = std::stoi(argv[l+1]);
        else std::cout << "Unknown option " << opt << "\n";
    }

    // Device info
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << "\n\n";

    // One shared cuBLAS handle for the whole run
    cublasHandle_t handle;
    cublasCreate(&handle);

    if (mode == 0) {
        // ── Task 1a / 2a: square sweep M=N ───────────────────────────────────
        std::cout << "=== Square sweep M=N, BLOCK_SIZE=" << BLOCK_SIZE
                  << ", repeat=" << repeat << " ===\n";

        int sizes[] = {
            100, 150, 200, 280, 380, 500, 650, 800, 1000,
            1200, 1400, 1600, 1900, 2200, 2500, 2800, 3100,
            3400, 3800, 4200, 4600, 5000, 5500, 6000, 6500,
            7000, 7500, 8000, 8500, 9000, 9500, 10000
        };
        int n_sizes = sizeof(sizes) / sizeof(sizes[0]);

        bool first = true;
        for (int i = 0; i < n_sizes; ++i) {
            int sz = sizes[i];
            if (sz < N_min || sz > N_max) continue;
            benchmark_matvec(sz, sz, repeat, first);
            benchmark_cublas(handle, sz, sz, repeat);
            std::cout << "\n";
            first = false;
        }

    } else if (mode == 1) {
        // ── Task 2b: fixed N=10000, vary M ───────────────────────────────────
        int fixed_N = 10000;
        std::cout << "=== Fixed N=" << fixed_N
                  << ", vary M, repeat=" << repeat << " ===\n";

        int sizes[] = {
            100, 150, 200, 280, 380, 500, 650, 800, 1000,
            1200, 1400, 1600, 1900, 2200, 2500, 2800, 3100,
            3400, 3800, 4200, 4600, 5000, 5500, 6000, 6500,
            7000, 7500, 8000, 8500, 9000, 9500, 10000
        };
        int n_sizes = sizeof(sizes) / sizeof(sizes[0]);

        bool first = true;
        for (int i = 0; i < n_sizes; ++i) {
            int M = sizes[i];
            benchmark_matvec(M, fixed_N, repeat, first);
            benchmark_cublas(handle, M, fixed_N, repeat);
            std::cout << "\n";
            first = false;
        }

    } else if (mode == 2) {
        // ── Task 2c: fixed M=16384, vary N 10..1000 ──────────────────────────
        int fixed_M = 16384;
        std::cout << "=== Fixed M=" << fixed_M
                  << ", vary N=10..1000, repeat=" << repeat << " ===\n";

        for (int N = 10; N <= 1000; N = (int)(N * 1.25) + 1) {
            benchmark_matvec(fixed_M, N, repeat, N == 10);
            benchmark_cublas(handle, fixed_M, N, repeat);
            std::cout << "\n";
        }
    }

    cublasDestroy(handle);
    return 0;
}
