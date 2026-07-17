#include <cublas_v2.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#define BLOCK_SIZE 256

// ── Kernel ────────────────────────────────────────────────────────────────────
// Grid : (N) blocks, one per output element y[col]
// Block: BLOCK_SIZE threads, each handling a stride of M rows
__global__ void matvec_T_kernel(int M, int N,
                                 const float* __restrict__ A,
                                 const float* __restrict__ x,
                                 float*       __restrict__ y)
{
    int col = blockIdx.x;          // which output element this block computes
    int tid = threadIdx.x;

    __shared__ float sdata[BLOCK_SIZE];

    // Each thread accumulates its share of rows
    float sum = 0.f;
    for (int row = tid; row < M; row += BLOCK_SIZE)
        sum += A[row + M * col] * x[row];

    sdata[tid] = sum;
    __syncthreads();

    // Standard shared-memory reduction
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0)
        y[col] = sdata[0];
}

// ── Helpers ───────────────────────────────────────────────────────────────────

void init_toeplitz(float* A, int M, int N) {
    for (int col = 0; col < N; ++col)
        for (int row = 0; row < M; ++row)
            A[row + M * col] = (float)(std::abs(row - col) + 1) / N;
}

void init_x(float* x, int M) {
    for (int i = 0; i < M; ++i)
        x[i] = (float)(i + 1) / M;
}

// CPU reference for A^T x
void cpu_matvec_T(const float* A, const float* x, float* y, int M, int N) {
    for (int col = 0; col < N; ++col) {
        y[col] = 0.f;
        for (int row = 0; row < M; ++row)
            y[col] += A[row + M * col] * x[row];
    }
}

float max_rel_error(const float* ref, const float* got, int n) {
    float err = 0.f;
    for (int i = 0; i < n; ++i) {
        float denom = std::fabs(ref[i]) + 1e-6f;
        err = std::fmax(err, std::fabs(ref[i] - got[i]) / denom);
    }
    return err;
}

// ── Benchmark: custom kernel ──────────────────────────────────────────────────

void benchmark_matvec_T(int M, int N, int n_repeat, bool do_verify) {
    float* h_A   = new float[M * N];
    float* h_x   = new float[M];
    float* h_y   = new float[N];
    float* h_ref = new float[N];

    init_toeplitz(h_A, M, N);
    init_x(h_x, M);
    if (do_verify)
        cpu_matvec_T(h_A, h_x, h_ref, M, N);

    float *d_A, *d_x, *d_y;
    cudaMalloc(&d_A, M * N * sizeof(float));
    cudaMalloc(&d_x,     M * sizeof(float));
    cudaMalloc(&d_y,     N * sizeof(float));

    cudaMemcpy(d_A, h_A, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x,     M * sizeof(float), cudaMemcpyHostToDevice);

    // One block per output element (column)
    dim3 block(BLOCK_SIZE);
    dim3 grid(N);

    // Warmup
    matvec_T_kernel<<<grid, block>>>(M, N, d_A, d_x, d_y);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double best_ms = 1e10, total_ms = 0.0;
    const int n_tests = 10;

    for (int t = 0; t < n_tests; ++t) {
        cudaEventRecord(start);
        for (int r = 0; r < n_repeat; ++r)
            matvec_T_kernel<<<grid, block>>>(M, N, d_A, d_x, d_y);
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
                  + (double)M     * sizeof(float)
                  + (double)N     * sizeof(float);
    double bw_GB_s = bytes / (best_ms / 1000.0) / 1e9;

    if (do_verify) {
        cudaMemcpy(h_y, d_y, N * sizeof(float), cudaMemcpyDeviceToHost);
        float err = max_rel_error(h_ref, h_y, N);
        std::cout << "  Validation (M=" << M << ",N=" << N << "): "
                  << (err < 1e-3f ? "PASSED" : "FAILED")
                  << "  max_rel_err=" << err << "\n";
    }

    std::cout << "M=" << std::setw(6) << M
              << " N=" << std::setw(6) << N
              << "  best=" << std::setw(8) << best_ms << " ms"
              << "  avg="  << std::setw(8) << avg_ms  << " ms"
              << "  BW="   << std::setw(8) << bw_GB_s << " GB/s"
              << "  [custom A^T x, grid=" << N << "]\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A); cudaFree(d_x); cudaFree(d_y);
    delete[] h_A; delete[] h_x; delete[] h_y; delete[] h_ref;
}

// ── Benchmark: cuBLAS (CUBLAS_OP_T = A^T * x) ────────────────────────────────

void benchmark_cublas_T(cublasHandle_t handle, int M, int N, int n_repeat) {
    float* h_A = new float[M * N];
    float* h_x = new float[M];

    init_toeplitz(h_A, M, N);
    init_x(h_x, M);

    float *d_A, *d_x, *d_y;
    cudaMalloc(&d_A, M * N * sizeof(float));
    cudaMalloc(&d_x,     M * sizeof(float));
    cudaMalloc(&d_y,     N * sizeof(float));

    cudaMemcpy(d_A, h_A, M * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x,     M * sizeof(float), cudaMemcpyHostToDevice);

    float alpha = 1.f, beta = 0.f;

    // CUBLAS_OP_T: treat A as transposed, so computes A^T * x
    // cublasSgemv(handle, op, rows_of_A, cols_of_A, ...)
    cublasSgemv(handle, CUBLAS_OP_T, M, N,
                &alpha, d_A, M, d_x, 1, &beta, d_y, 1);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double best_ms = 1e10, total_ms = 0.0;
    const int n_tests = 10;

    for (int t = 0; t < n_tests; ++t) {
        cudaEventRecord(start);
        for (int r = 0; r < n_repeat; ++r)
            cublasSgemv(handle, CUBLAS_OP_T, M, N,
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
                  + (double)M     * sizeof(float)
                  + (double)N     * sizeof(float);
    double bw_GB_s = bytes / (best_ms / 1000.0) / 1e9;

    std::cout << "M=" << std::setw(6) << M
              << " N=" << std::setw(6) << N
              << "  best=" << std::setw(8) << best_ms << " ms"
              << "  avg="  << std::setw(8) << avg_ms  << " ms"
              << "  BW="   << std::setw(8) << bw_GB_s << " GB/s"
              << "  [cuBLAS A^T x]\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_A); cudaFree(d_x); cudaFree(d_y);
    delete[] h_A; delete[] h_x;
}

// ── main ──────────────────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {
    int N    = 5000;
    int repeat = 50;

    for (int l = 1; l < argc; l += 2) {
        std::string opt = argv[l];
        if      (opt == "-N")      N      = std::stoi(argv[l+1]);
        else if (opt == "-repeat") repeat = std::stoi(argv[l+1]);
        else std::cout << "Unknown option " << opt << "\n";
    }
    int M = N;  // square as required by task 3

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << "\n\n";

    cublasHandle_t handle;
    cublasCreate(&handle);

    std::cout << "=== A^T x, M=N=" << N << ", repeat=" << repeat << " ===\n";
    benchmark_matvec_T(M, N, repeat, true);
    benchmark_cublas_T(handle, M, N, repeat);

    cublasDestroy(handle);
    return 0;
}
