#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

void checkCuda(cudaError_t error, const char *operation) {
    if (error != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(error) << '\n';
        std::exit(1);
    }
}

void checkCublas(cublasStatus_t status, const char *operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << operation << ": cuBLAS status " << static_cast<int>(status) << '\n';
        std::exit(1);
    }
}

struct Options {
    std::string input;
    std::string output;
    std::string mode = "tiled";
    int tile = 16;
    int warmup = 3;
    int repeat = 10;
    int bankIterations = 4096;
    bool help = false;
    bool bankTest = false;
};

void printHelp() {
    std::cout << "Usage: ./build/submission --input FILE --output FILE [options]\n"
              << "       ./build/submission --bank-test [options]\n\n"
              << "Input: M K N, then A (M x K) and B (K x N), row-major FP32.\n"
              << "Output: M N, then C (M x N), row-major FP32.\n\n"
              << "Options:\n"
              << "  --mode naive|tiled       Output kernel (default: tiled)\n"
              << "  --tile 8|16|32           Tile size for tiled kernel (default: 16)\n"
              << "  --warmup N               Warmup launches (default: 3)\n"
              << "  --repeat N               Timed launches (default: 10)\n"
              << "  --bank-test              Run the shared-memory bank conflict test\n"
              << "  --bank-iterations N      Loads per thread in bank test (default: 4096)\n"
              << "  --help                   Show this message\n";
}

int parseInt(const char *value, const char *name) {
    try {
        std::size_t used = 0;
        int result = std::stoi(value, &used);
        if (value[used] != '\0') {
            throw std::invalid_argument("trailing characters");
        }
        return result;
    } catch (...) {
        std::cerr << "Invalid value for " << name << ": " << value << '\n';
        std::exit(2);
    }
}

Options parseOptions(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help") {
            options.help = true;
        } else if (arg == "--bank-test") {
            options.bankTest = true;
        } else if (arg == "--input" || arg == "--output" || arg == "--mode" || arg == "--tile" ||
                   arg == "--warmup" || arg == "--repeat" || arg == "--bank-iterations") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << '\n';
                std::exit(2);
            }
            const char *value = argv[++i];
            if (arg == "--input") {
                options.input = value;
            } else if (arg == "--output") {
                options.output = value;
            } else if (arg == "--mode") {
                options.mode = value;
            } else if (arg == "--tile") {
                options.tile = parseInt(value, "--tile");
            } else if (arg == "--warmup") {
                options.warmup = parseInt(value, "--warmup");
            } else if (arg == "--repeat") {
                options.repeat = parseInt(value, "--repeat");
            } else if (arg == "--bank-iterations") {
                options.bankIterations = parseInt(value, "--bank-iterations");
            }
        } else {
            std::cerr << "Unknown argument: " << arg << '\n';
            std::exit(2);
        }
    }
    return options;
}

bool checkedProduct(std::size_t a, std::size_t b, std::size_t *result) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        return false;
    }
    *result = a * b;
    return true;
}

void readInput(const std::string &path, int *m, int *k, int *n, std::vector<float> *a,
               std::vector<float> *b) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "Cannot open input file: " << path << '\n';
        std::exit(2);
    }

    long long mm, kk, nn;
    if (!(file >> mm >> kk >> nn) || mm <= 0 || kk <= 0 || nn <= 0 ||
        mm > std::numeric_limits<int>::max() || kk > std::numeric_limits<int>::max() ||
        nn > std::numeric_limits<int>::max()) {
        std::cerr << "Invalid matrix dimensions. M, K and N must be positive integers.\n";
        std::exit(2);
    }

    *m = static_cast<int>(mm);
    *k = static_cast<int>(kk);
    *n = static_cast<int>(nn);

    std::size_t aSize, bSize;
    if (!checkedProduct(static_cast<std::size_t>(*m), static_cast<std::size_t>(*k), &aSize) ||
        !checkedProduct(static_cast<std::size_t>(*k), static_cast<std::size_t>(*n), &bSize)) {
        std::cerr << "Matrix is too large.\n";
        std::exit(2);
    }

    a->resize(aSize);
    b->resize(bSize);
    for (float &value : *a) {
        if (!(file >> value) || !std::isfinite(value)) {
            std::cerr << "Invalid value in matrix A.\n";
            std::exit(2);
        }
    }
    for (float &value : *b) {
        if (!(file >> value) || !std::isfinite(value)) {
            std::cerr << "Invalid value in matrix B.\n";
            std::exit(2);
        }
    }
}

__global__ void naiveKernel(const float *a, const float *b, float *c, int m, int k, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int count = m * n;
    if (index >= count) {
        return;
    }

    int row = index / n;
    int col = index % n;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum = fmaf(a[row * k + i], b[i * n + col], sum);
    }
    c[index] = sum;
}

template <int TILE>
__global__ void tiledKernel(const float *a, const float *b, float *c, int m, int k, int n) {
    __shared__ float tileA[TILE][TILE];
    __shared__ float tileB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    int tileCount = (k + TILE - 1) / TILE;
    for (int tile = 0; tile < tileCount; ++tile) {
        int aCol = tile * TILE + threadIdx.x;
        int bRow = tile * TILE + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] = (row < m && aCol < k) ? a[row * k + aCol] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] = (bRow < k && col < n) ? b[bRow * n + col] : 0.0f;
        __syncthreads();

        for (int i = 0; i < TILE; ++i) {
            sum = fmaf(tileA[threadIdx.y][i], tileB[i][threadIdx.x], sum);
        }
        __syncthreads();
    }

    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}

__global__ void bankConflictKernel(float *output, int stride, int iterations) {
    extern __shared__ float shared[];
    int lane = threadIdx.x;
    volatile float *values = shared;
    values[lane * stride] = static_cast<float>(lane + 1);
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < iterations; ++i) {
        sum += values[lane * stride];
    }
    output[lane] = sum;
}

double median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 0) {
        return (static_cast<double>(values[middle - 1]) + values[middle]) / 2.0;
    }
    return values[middle];
}

template <typename Function> double benchmark(Function function, int warmup, int repeat) {
    for (int i = 0; i < warmup; ++i) {
        function();
    }
    checkCuda(cudaDeviceSynchronize(), "warmup synchronization");

    cudaEvent_t start, stop;
    checkCuda(cudaEventCreate(&start), "cudaEventCreate start");
    checkCuda(cudaEventCreate(&stop), "cudaEventCreate stop");
    std::vector<float> times;
    times.reserve(repeat);

    for (int i = 0; i < repeat; ++i) {
        checkCuda(cudaEventRecord(start), "cudaEventRecord start");
        function();
        checkCuda(cudaEventRecord(stop), "cudaEventRecord stop");
        checkCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
        float milliseconds = 0.0f;
        checkCuda(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
        times.push_back(milliseconds);
    }

    checkCuda(cudaEventDestroy(start), "cudaEventDestroy start");
    checkCuda(cudaEventDestroy(stop), "cudaEventDestroy stop");
    return median(times);
}

void runBankTest(const Options &options) {
    float *deviceOutput = nullptr;
    checkCuda(cudaMalloc(&deviceOutput, 32 * sizeof(float)), "cudaMalloc bank output");

    double unpadded = benchmark(
        [&]() {
            bankConflictKernel<<<1, 32, 32 * 32 * sizeof(float)>>>(deviceOutput, 32,
                                                                   options.bankIterations);
            checkCuda(cudaGetLastError(), "bankConflictKernel unpadded");
        },
        options.warmup, options.repeat);

    double padded = benchmark(
        [&]() {
            bankConflictKernel<<<1, 32, 32 * 33 * sizeof(float)>>>(deviceOutput, 33,
                                                                   options.bankIterations);
            checkCuda(cudaGetLastError(), "bankConflictKernel padded");
        },
        options.warmup, options.repeat);

    std::cout << "Bank conflict experiment\n"
              << "Iterations per thread: " << options.bankIterations << '\n'
              << "Shared [32][32], stride 32: " << unpadded << " ms\n"
              << "Shared [32][33], stride 33: " << padded << " ms\n";
    checkCuda(cudaFree(deviceOutput), "cudaFree bank output");
}

template <typename Function> void launchAndCheck(Function function, const char *name) {
    function();
    checkCuda(cudaGetLastError(), name);
}

int main(int argc, char **argv) {
    Options options = parseOptions(argc, argv);
    if (options.help) {
        printHelp();
        return 0;
    }
    if (options.warmup < 0 || options.repeat < 1 || options.bankIterations < 1) {
        std::cerr << "warmup must be >= 0; repeat and bank-iterations must be > 0.\n";
        return 2;
    }
    if (options.tile != 8 && options.tile != 16 && options.tile != 32) {
        std::cerr << "--tile must be 8, 16 or 32.\n";
        return 2;
    }
    if (options.bankTest) {
        runBankTest(options);
        return 0;
    }
    if (options.input.empty() || options.output.empty() ||
        (options.mode != "naive" && options.mode != "tiled")) {
        std::cerr << "Use --input, --output and --mode naive|tiled.\n";
        return 2;
    }

    int m, k, n;
    std::vector<float> hostA, hostB;
    readInput(options.input, &m, &k, &n, &hostA, &hostB);
    std::size_t cSize = static_cast<std::size_t>(m) * n;
    if (cSize > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        hostA.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        hostB.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        std::cerr << "Matrix dimensions are too large for this implementation.\n";
        return 2;
    }

    float *deviceA = nullptr;
    float *deviceB = nullptr;
    float *deviceNaive = nullptr;
    float *deviceTiled = nullptr;
    float *deviceCublas = nullptr;
    double *deviceA64 = nullptr;
    double *deviceB64 = nullptr;
    double *deviceAbsA64 = nullptr;
    double *deviceAbsB64 = nullptr;
    double *deviceReference = nullptr;
    double *deviceSumAbs = nullptr;

    checkCuda(cudaMalloc(&deviceA, hostA.size() * sizeof(float)), "cudaMalloc A");
    checkCuda(cudaMalloc(&deviceB, hostB.size() * sizeof(float)), "cudaMalloc B");
    checkCuda(cudaMalloc(&deviceNaive, cSize * sizeof(float)), "cudaMalloc naive C");
    checkCuda(cudaMalloc(&deviceTiled, cSize * sizeof(float)), "cudaMalloc tiled C");
    checkCuda(cudaMalloc(&deviceCublas, cSize * sizeof(float)), "cudaMalloc cuBLAS C");

    std::vector<double> hostA64(hostA.begin(), hostA.end());
    std::vector<double> hostB64(hostB.begin(), hostB.end());
    std::vector<double> hostAbsA64(hostA.size());
    std::vector<double> hostAbsB64(hostB.size());
    std::transform(hostA64.begin(), hostA64.end(), hostAbsA64.begin(),
                   [](double value) { return std::abs(value); });
    std::transform(hostB64.begin(), hostB64.end(), hostAbsB64.begin(),
                   [](double value) { return std::abs(value); });

    checkCuda(cudaMalloc(&deviceA64, hostA64.size() * sizeof(double)), "cudaMalloc A64");
    checkCuda(cudaMalloc(&deviceB64, hostB64.size() * sizeof(double)), "cudaMalloc B64");
    checkCuda(cudaMalloc(&deviceAbsA64, hostAbsA64.size() * sizeof(double)), "cudaMalloc abs A64");
    checkCuda(cudaMalloc(&deviceAbsB64, hostAbsB64.size() * sizeof(double)), "cudaMalloc abs B64");
    checkCuda(cudaMalloc(&deviceReference, cSize * sizeof(double)), "cudaMalloc reference");
    checkCuda(cudaMalloc(&deviceSumAbs, cSize * sizeof(double)), "cudaMalloc sum abs");

    cudaEvent_t transferStart, transferStop;
    checkCuda(cudaEventCreate(&transferStart), "cudaEventCreate transfer start");
    checkCuda(cudaEventCreate(&transferStop), "cudaEventCreate transfer stop");
    checkCuda(cudaEventRecord(transferStart), "record H2D start");
    checkCuda(
        cudaMemcpy(deviceA, hostA.data(), hostA.size() * sizeof(float), cudaMemcpyHostToDevice),
        "copy A H2D");
    checkCuda(
        cudaMemcpy(deviceB, hostB.data(), hostB.size() * sizeof(float), cudaMemcpyHostToDevice),
        "copy B H2D");
    checkCuda(cudaEventRecord(transferStop), "record H2D stop");
    checkCuda(cudaEventSynchronize(transferStop), "sync H2D");
    float h2dMilliseconds = 0.0f;
    checkCuda(cudaEventElapsedTime(&h2dMilliseconds, transferStart, transferStop), "H2D time");

    checkCuda(cudaMemcpy(deviceA64, hostA64.data(), hostA64.size() * sizeof(double),
                         cudaMemcpyHostToDevice),
              "copy A64");
    checkCuda(cudaMemcpy(deviceB64, hostB64.data(), hostB64.size() * sizeof(double),
                         cudaMemcpyHostToDevice),
              "copy B64");
    checkCuda(cudaMemcpy(deviceAbsA64, hostAbsA64.data(), hostAbsA64.size() * sizeof(double),
                         cudaMemcpyHostToDevice),
              "copy abs A64");
    checkCuda(cudaMemcpy(deviceAbsB64, hostAbsB64.data(), hostAbsB64.size() * sizeof(double),
                         cudaMemcpyHostToDevice),
              "copy abs B64");

    cublasHandle_t handle;
    checkCublas(cublasCreate(&handle), "cublasCreate");
    checkCublas(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    const double oneDouble = 1.0;
    const double zeroDouble = 0.0;
    checkCublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &oneDouble, deviceB64, n,
                            deviceA64, k, &zeroDouble, deviceReference, n),
                "cublasDgemm reference");
    checkCublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &oneDouble, deviceAbsB64, n,
                            deviceAbsA64, k, &zeroDouble, deviceSumAbs, n),
                "cublasDgemm error bound");

    int naiveBlocks = static_cast<int>((cSize + 255) / 256);
    double naiveMs = benchmark(
        [&]() {
            launchAndCheck(
                [&]() {
                    naiveKernel<<<naiveBlocks, 256>>>(deviceA, deviceB, deviceNaive, m, k, n);
                },
                "naiveKernel");
        },
        options.warmup, options.repeat);

    double tiledMs = 0.0;
    dim3 block(options.tile, options.tile);
    dim3 grid((n + options.tile - 1) / options.tile, (m + options.tile - 1) / options.tile);
    auto tiledLaunch = [&]() {
        if (options.tile == 8) {
            tiledKernel<8><<<grid, block>>>(deviceA, deviceB, deviceTiled, m, k, n);
        } else if (options.tile == 16) {
            tiledKernel<16><<<grid, block>>>(deviceA, deviceB, deviceTiled, m, k, n);
        } else {
            tiledKernel<32><<<grid, block>>>(deviceA, deviceB, deviceTiled, m, k, n);
        }
        checkCuda(cudaGetLastError(), "tiledKernel");
    };
    tiledMs = benchmark(tiledLaunch, options.warmup, options.repeat);

    const float oneFloat = 1.0f;
    const float zeroFloat = 0.0f;
    double cublasMs = benchmark(
        [&]() {
            checkCublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &oneFloat, deviceB,
                                    n, deviceA, k, &zeroFloat, deviceCublas, n),
                        "cublasSgemm");
        },
        options.warmup, options.repeat);

    std::vector<double> reference(cSize);
    std::vector<double> sumAbs(cSize);
    std::vector<float> naive(cSize);
    std::vector<float> tiled(cSize);
    std::vector<float> cublas(cSize);
    checkCuda(cudaMemcpy(reference.data(), deviceReference, cSize * sizeof(double),
                         cudaMemcpyDeviceToHost),
              "copy reference D2H");
    checkCuda(
        cudaMemcpy(sumAbs.data(), deviceSumAbs, cSize * sizeof(double), cudaMemcpyDeviceToHost),
        "copy sum abs D2H");
    checkCuda(cudaMemcpy(naive.data(), deviceNaive, cSize * sizeof(float), cudaMemcpyDeviceToHost),
              "copy naive D2H");
    checkCuda(cudaMemcpy(tiled.data(), deviceTiled, cSize * sizeof(float), cudaMemcpyDeviceToHost),
              "copy tiled D2H");
    checkCuda(
        cudaMemcpy(cublas.data(), deviceCublas, cSize * sizeof(float), cudaMemcpyDeviceToHost),
        "copy cuBLAS D2H");

    double u = std::ldexp(1.0, -24);
    double q = 2.0 * k * u;
    double gamma = q < 1.0 ? q / (1.0 - q) : std::numeric_limits<double>::infinity();
    double maxNaiveError = 0.0;
    double maxTiledError = 0.0;
    double maxCublasError = 0.0;
    for (std::size_t i = 0; i < cSize; ++i) {
        double tolerance =
            gamma * sumAbs[i] + 8.0 * std::numeric_limits<double>::epsilon() *
                                    std::max({1.0, std::abs(reference[i]), sumAbs[i]});
        double errorNaive = std::abs(static_cast<double>(naive[i]) - reference[i]);
        double errorTiled = std::abs(static_cast<double>(tiled[i]) - reference[i]);
        double errorCublas = std::abs(static_cast<double>(cublas[i]) - reference[i]);
        if (!std::isfinite(naive[i]) || !std::isfinite(tiled[i]) || !std::isfinite(cublas[i]) ||
            errorNaive > tolerance || errorTiled > tolerance || errorCublas > tolerance) {
            std::cerr << "Validation failed at element " << i << ". tolerance=" << tolerance
                      << ", naive error=" << errorNaive << ", tiled error=" << errorTiled
                      << ", cuBLAS error=" << errorCublas << '\n';
            return 1;
        }
        maxNaiveError = std::max(maxNaiveError, errorNaive);
        maxTiledError = std::max(maxTiledError, errorTiled);
        maxCublasError = std::max(maxCublasError, errorCublas);
    }

    checkCuda(cudaEventRecord(transferStart), "record D2H start");
    std::vector<float> output(cSize);
    checkCuda(cudaMemcpy(output.data(), options.mode == "naive" ? deviceNaive : deviceTiled,
                         cSize * sizeof(float), cudaMemcpyDeviceToHost),
              "copy selected output D2H");
    checkCuda(cudaEventRecord(transferStop), "record D2H stop");
    checkCuda(cudaEventSynchronize(transferStop), "sync D2H");
    float d2hMilliseconds = 0.0f;
    checkCuda(cudaEventElapsedTime(&d2hMilliseconds, transferStart, transferStop), "D2H time");

    std::ofstream out(options.output);
    if (!out) {
        std::cerr << "Cannot open output file: " << options.output << '\n';
        return 1;
    }
    out << m << ' ' << n << '\n' << std::setprecision(9);
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            if (col != 0) {
                out << ' ';
            }
            out << output[static_cast<std::size_t>(row) * n + col];
        }
        out << '\n';
    }
    if (!out) {
        std::cerr << "Failed to write output file.\n";
        return 1;
    }

    double operations = 2.0 * static_cast<double>(m) * n * k;
    auto gflops = [operations](double milliseconds) { return operations / (milliseconds * 1.0e6); };
    std::cout << std::fixed << std::setprecision(4) << "M: " << m << ", K: " << k << ", N: " << n
              << '\n'
              << "Output mode: " << options.mode << '\n'
              << "Tile: " << options.tile << " x " << options.tile << '\n'
              << "Warmup: " << options.warmup << ", repeat: " << options.repeat << '\n'
              << "H2D (FP32 A and B): " << h2dMilliseconds << " ms\n"
              << "Naive kernel: " << naiveMs << " ms, " << gflops(naiveMs) << " GFLOP/s\n"
              << "Tiled kernel: " << tiledMs << " ms, " << gflops(tiledMs) << " GFLOP/s\n"
              << "cuBLAS SGEMM: " << cublasMs << " ms, " << gflops(cublasMs) << " GFLOP/s\n"
              << "D2H (selected output): " << d2hMilliseconds << " ms\n"
              << "Shared memory per tiled block: "
              << 2 * options.tile * options.tile * sizeof(float) << " bytes\n"
              << "Max abs error vs FP64 cuBLAS reference: naive=" << maxNaiveError
              << ", tiled=" << maxTiledError << ", cuBLAS=" << maxCublasError << '\n'
              << "Validation: OK\n";

    checkCublas(cublasDestroy(handle), "cublasDestroy");
    checkCuda(cudaEventDestroy(transferStart), "cudaEventDestroy transfer start");
    checkCuda(cudaEventDestroy(transferStop), "cudaEventDestroy transfer stop");
    checkCuda(cudaFree(deviceA), "cudaFree A");
    checkCuda(cudaFree(deviceB), "cudaFree B");
    checkCuda(cudaFree(deviceNaive), "cudaFree naive C");
    checkCuda(cudaFree(deviceTiled), "cudaFree tiled C");
    checkCuda(cudaFree(deviceCublas), "cudaFree cuBLAS C");
    checkCuda(cudaFree(deviceA64), "cudaFree A64");
    checkCuda(cudaFree(deviceB64), "cudaFree B64");
    checkCuda(cudaFree(deviceAbsA64), "cudaFree abs A64");
    checkCuda(cudaFree(deviceAbsB64), "cudaFree abs B64");
    checkCuda(cudaFree(deviceReference), "cudaFree reference");
    checkCuda(cudaFree(deviceSumAbs), "cudaFree sum abs");
    return 0;
}
