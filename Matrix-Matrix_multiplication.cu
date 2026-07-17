#include <chrono>
#include "cublas_v2.h"
#include <cmath>
#include <iomanip>
#include <iostream>

#define BLOCK_SIZE 32

    __global__ void matmul_tiled(int M, int N, int K, const float* A, const float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // Row in C
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // Column in C

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    __shared__ float tile_A[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float tile_B[BLOCK_SIZE][BLOCK_SIZE];

    float sum = 0.0f;

    int num_tiles = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for(int t = 0; t < num_tiles; ++t) {
        // Load tile of A (M x N matrix)
        int a_row = blockIdx.y * BLOCK_SIZE + ty;
        int a_col = t * BLOCK_SIZE + tx;
        if(a_row < M && a_col < N) {
            tile_A[ty][tx] = A[a_row + M * a_col];  // Column-major: row + M*col
            
        } else {
            tile_A[ty][tx] = 0.0f;
        }

        // Load tile of B (N x K matrix)
        int b_row = t * BLOCK_SIZE + ty;
        int b_col = blockIdx.x * BLOCK_SIZE + tx;
        if(b_row < N && b_col < K) {
            tile_B[ty][tx] = B[b_row + N * b_col];  // Column-major: row + N*col
            //tile_B[ty][tx] = (b_row < N && b_col < K) ? B[b_row + N * b_col] : 0.0f;
        } else {
            tile_B[ty][tx] = 0.0f;
        }

        __syncthreads();

        // Compute partial product for this tile
        for(int k = 0; k < BLOCK_SIZE; ++k) {
            sum += tile_A[ty][k] * tile_B[k][tx];
        }

        __syncthreads();
    }


    // Write result to C (M x K matrix)
    if(row < M && col < K) {
        C[row + M * col] = sum;  // Column-major: row + M*col
    }
}

// ── helpers ──────────────────────────────────────────────────────────────────

// Toeplitz matrix: A[row, col] = row - col + N  (column-major)
void init_toeplitz(float* A, int M, int N) {
    for (int col = 0; col < N; ++col)
        for (int row = 0; row < M; ++row)
            A[row + M * col] = (float)(row - col + N);
}

// B[row, col] = row + col + 1  (column-major)
void init_B(float* B, int N, int K) {
    for (int col = 0; col < K; ++col)
        for (int row = 0; row < N; ++row)
            B[row + N * col] = (float)(row + col + 1);
}

void cpu_matmul(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) {
            C[i + M * k] = 0.f;
            for (int j = 0; j < N; ++j)
                C[i + M * k] += A[i + M * j] * B[j + N * k];
        }
}

float max_error(const float* ref, const float* got, int n) {
    float err = 0.f;
    for (int i = 0; i < n; ++i)
        err = fmaxf(err, fabsf(ref[i] - got[i]));
    return err;
}

// ── benchmark ────────────────────────────────────────────────────────────────

void benchmark_matmul(int N, int n_repeat) {
    int M = N, K = N;

    // host memory
    float* h_A     = new float[M * N];
    float* h_B     = new float[N * K];
    float* h_C     = new float[M * K];
    float* h_C_ref = new float[M * K];

    init_toeplitz(h_A, M, N);
    init_B(h_B, N, K);

    // CPU reference only for small sizes (it's O(N^3))
    bool do_verify = (N <= 512);
    if (do_verify)
        cpu_matmul(h_A, h_B, h_C_ref, M, N, K);

    // device memory
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * N * sizeof(float));
    cudaMalloc(&d_B, N * K * sizeof(float));
    cudaMalloc(&d_C, M * K * sizeof(float));

    cudaMemcpy(d_A, h_A, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, N * K * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    dim3 grid((K + BLOCK_SIZE - 1) / BLOCK_SIZE,
              (M + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // warmup
    cudaMemset(d_C, 0, M * K * sizeof(float));
    matmul_tiled<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
    cudaDeviceSynchronize();

    // timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double best_ms = 1e10, total_ms = 0.0;
    const int n_tests = 3;

    for (int t = 0; t < n_tests; ++t) {
        cudaMemset(d_C, 0, M * K * sizeof(float));   // reset before each run
        cudaEventRecord(start);
        for (int r = 0; r < n_repeat; ++r) {
            cudaMemset(d_C, 0, M * K * sizeof(float));
            matmul_tiled<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.f;
        cudaEventElapsedTime(&ms, start, stop);
        double avg = ms / n_repeat;
        best_ms   = fmin(best_ms, avg);
        total_ms += avg;
    }

    double avg_ms  = total_ms / n_tests;
    double gflops  = (2.0 * M * N * K) / (best_ms / 1000.0) / 1e9;

    // verify using the last run's output
    cudaMemcpy(h_C, d_C, M * K * sizeof(float), cudaMemcpyDeviceToHost);
    float err = do_verify ? max_error(h_C_ref, h_C, M * K) : -1.f;

    std::cout << "N=" << std::setw(5) << N
              << "  best=" << std::setw(9) << best_ms  << " ms"
              << "  avg="  << std::setw(9) << avg_ms   << " ms"
              << "  perf=" << std::setw(8) << gflops   << " GFLOPs/s";
    if (do_verify)
        std::cout << "  max_err=" << err;
    else
        std::cout << "  verify=skipped";
    std::cout << "\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    delete[] h_A; delete[] h_B; delete[] h_C; delete[] h_C_ref;
}


void benchmark_cublas(int N, int n_repeat) {
    int M = N, K = N;

    float* h_A = new float[M * N];
    float* h_B = new float[N * K];
    float* h_C = new float[M * K];

    init_toeplitz(h_A, M, N);
    init_B(h_B, N, K);

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, M * N * sizeof(float));
    cudaMalloc(&d_B, N * K * sizeof(float));
    cudaMalloc(&d_C, M * K * sizeof(float));

    cudaMemcpy(d_A, h_A, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, N * K * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.f, beta = 0.f;

    // warmup
    cudaMemset(d_C, 0, M * K * sizeof(float));
    cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, K, N,
                &alpha, d_A, M, d_B, N, &beta, d_C, M);
    cudaDeviceSynchronize();

    // timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double best_ms = 1e10, total_ms = 0.0;
    const int n_tests = 3;

    for (int t = 0; t < n_tests; ++t) {
        cudaMemset(d_C, 0, M * K * sizeof(float));
        cudaEventRecord(start);
        for (int r = 0; r < n_repeat; ++r) {
            cudaMemset(d_C, 0, M * K * sizeof(float));
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, M, K, N,
                        &alpha, d_A, M, d_B, N, &beta, d_C, M);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.f;
        cudaEventElapsedTime(&ms, start, stop);
        double avg = ms / n_repeat;
        best_ms   = fmin(best_ms, avg);
        total_ms += avg;
    }

    double avg_ms = total_ms / n_tests;
    double gflops = (2.0 * M * N * K) / (best_ms / 1000.0) / 1e9;

    std::cout << "N=" << std::setw(5) << N
              << "  best=" << std::setw(9) << best_ms << " ms"
              << "  avg="  << std::setw(9) << avg_ms  << " ms"
              << "  perf=" << std::setw(8) << gflops  << " GFLOPs/s"
              << "  [cuBLAS]\n";

    cublasDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    delete[] h_A; delete[] h_B; delete[] h_C;
}

void benchmark_cpu(int N, int n_repeat) {
    int M = N, K = N;

    float* h_A = new float[M * N];
    float* h_B = new float[N * K];
    float* h_C = new float[M * K];

    init_toeplitz(h_A, M, N);
    init_B(h_B, N, K);

    // warmup
    cpu_matmul(h_A, h_B, h_C, M, N, K);

    double best_ms = 1e10, total_ms = 0.0;
    const int n_tests = 3;   // fewer tests — CPU is slow for large N

    for (int t = 0; t < n_tests; ++t) {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < n_repeat; ++r)
            cpu_matmul(h_A, h_B, h_C, M, N, K);
        auto t1 = std::chrono::high_resolution_clock::now();

        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / n_repeat;
        best_ms   = std::min(best_ms, ms);
        total_ms += ms;
    }

    double avg_ms  = total_ms / n_tests;
    double gflops  = (2.0 * M * N * K) / (best_ms / 1000.0) / 1e9;

    std::cout << "N=" << std::setw(5) << N
              << "  best=" << std::setw(9) << best_ms << " ms"
              << "  avg="  << std::setw(9) << avg_ms  << " ms"
              << "  perf=" << std::setw(8) << gflops  << " GFLOPs/s"
              << "  [CPU]\n";

    delete[] h_A; delete[] h_B; delete[] h_C;
}


int main(int argc, char* argv[]) {
    int N_min  = 100;
    int N_max  = 5000;
    int repeat = 5;

    // parse arguments FIRST
    for (int l = 1; l < argc; l += 2) {
        std::string opt = argv[l];
        if      (opt == "-min")    N_min  = std::stoi(argv[l+1]);
        else if (opt == "-max")    N_max  = std::stoi(argv[l+1]);
        else if (opt == "-repeat") repeat = std::stoi(argv[l+1]);
        else std::cout << "Unknown option " << opt << "\n";
    }

    std::cout << "Matrix-matrix multiplication benchmark (tiled, BLOCK_SIZE="
              << BLOCK_SIZE << ")\n";
    std::cout << "N_min=" << N_min << " N_max=" << N_max
              << " repeat=" << repeat << "\n\n";

    // single loop, both kernels side by side

/*
    for (int n = N_min; n <= N_max; n = (int)(n * 1.18) + 1) {
        n = (n + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
        benchmark_matmul(n, repeat);
        benchmark_cublas(n, repeat);
        std::cout << "\n";
        if (n >= N_max) break;
    }
*/

    for (int n = N_min; n <= N_max; n = (int)(n * 1.18) + 1) {
    n = (n + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE;
    benchmark_cpu(n, repeat);        // ← new
    benchmark_matmul(n, repeat);
    benchmark_cublas(n, repeat);
    std::cout << "\n";
    if (n >= N_max) break;
    }

    return 0;
}
