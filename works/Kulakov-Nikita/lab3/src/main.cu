#include <cuda_runtime.h>
#include <png.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

void checkCuda(cudaError_t error, const char *operation) {
    if (error != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(error) << '\n';
        std::exit(1);
    }
}

struct Options {
    std::string input;
    std::string output;
    std::string grayOutput;
    std::string mode = "global";
    int block = 16;
    int repeat = 30;
    bool help = false;
};

void printHelp() {
    std::cout
        << "Usage: ./build/submission --input input.png --output output.png [options]\n\n"
        << "Options:\n"
        << "  --mode global|shared|shared_opt  Kernel variant (default: global)\n"
        << "  --block 8|16|32        Square block side (default: 16)\n"
        << "  Warmup launches: exactly 1 (fixed)\n"
        << "  --repeat N             Timed launches (default: 30)\n"
        << "  --gray-output FILE     Save the grayscale image sent to the GPU\n"
        << "  --help                 Show this message\n\n"
        << "Input and output are PNG files. Output is 8-bit grayscale.\n"
        << "Grayscale: (299 * R + 587 * G + 114 * B + 500) / 1000.\n";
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
        } else if (arg == "--input" || arg == "--output" || arg == "--mode" ||
                   arg == "--block" || arg == "--repeat" ||
                   arg == "--gray-output") {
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
            } else if (arg == "--block") {
                options.block = parseInt(value, "--block");
            } else if (arg == "--repeat") {
                options.repeat = parseInt(value, "--repeat");
            } else {
                options.grayOutput = value;
            }
        } else {
            std::cerr << "Unknown argument: " << arg << '\n';
            std::exit(2);
        }
    }

    return options;
}

void readPngGray(const std::string &path, int *width, int *height,
                 std::vector<unsigned char> *pixels) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;

    if (!png_image_begin_read_from_file(&image, path.c_str())) {
        std::cerr << "Cannot read PNG " << path << ": " << image.message << '\n';
        std::exit(2);
    }

    if (image.width == 0 || image.height == 0 ||
        image.width > static_cast<png_uint_32>(std::numeric_limits<int>::max()) ||
        image.height > static_cast<png_uint_32>(std::numeric_limits<int>::max())) {
        std::cerr << "Invalid PNG dimensions.\n";
        png_image_free(&image);
        std::exit(2);
    }

    *width = static_cast<int>(image.width);
    *height = static_cast<int>(image.height);

    std::size_t pixelCount = static_cast<std::size_t>(*width) * *height;
    if (pixelCount > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        std::cerr << "Image is too large for this implementation.\n";
        png_image_free(&image);
        std::exit(2);
    }

    image.format = PNG_FORMAT_RGB;
    std::vector<unsigned char> rgb(PNG_IMAGE_SIZE(image));

    if (!png_image_finish_read(&image, nullptr, rgb.data(), 0, nullptr)) {
        std::cerr << "Cannot decode PNG " << path << ": " << image.message << '\n';
        png_image_free(&image);
        std::exit(2);
    }

    pixels->resize(pixelCount);

    for (std::size_t i = 0; i < pixelCount; ++i) {
        unsigned int red = rgb[3 * i];
        unsigned int green = rgb[3 * i + 1];
        unsigned int blue = rgb[3 * i + 2];
        unsigned int gray = (299 * red + 587 * green + 114 * blue + 500) / 1000;
        (*pixels)[i] = static_cast<unsigned char>(gray);
    }

    png_image_free(&image);
}

void writePngGray(const std::string &path, int width, int height,
                  const std::vector<unsigned char> &pixels) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = static_cast<png_uint_32>(width);
    image.height = static_cast<png_uint_32>(height);
    image.format = PNG_FORMAT_GRAY;

    if (!png_image_write_to_file(&image, path.c_str(), 0, pixels.data(), 0, nullptr)) {
        std::cerr << "Cannot write PNG " << path << ": " << image.message << '\n';
        png_image_free(&image);
        std::exit(1);
    }

    png_image_free(&image);
}

__device__ unsigned char makeSobelPixel(int p00, int p01, int p02, int p10, int p12,
                                        int p20, int p21, int p22) {
    int gx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;
    int gy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;

    int magnitudeSquared = gx * gx + gy * gy;
    if (magnitudeSquared >= 255 * 255) {
        return 255;
    }

    float magnitude = sqrtf(static_cast<float>(magnitudeSquared));
    int value = static_cast<int>(floorf(magnitude + 0.5f));
    return static_cast<unsigned char>(value);
}

__global__ void sobelGlobalKernel(const unsigned char *input, unsigned char *output,
                                  int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    if (width < 3 || height < 3 || x == 0 || y == 0 || x == width - 1 ||
        y == height - 1) {
        output[y * width + x] = 0;
        return;
    }

    int p00 = input[(y - 1) * width + x - 1];
    int p01 = input[(y - 1) * width + x];
    int p02 = input[(y - 1) * width + x + 1];
    int p10 = input[y * width + x - 1];
    int p12 = input[y * width + x + 1];
    int p20 = input[(y + 1) * width + x - 1];
    int p21 = input[(y + 1) * width + x];
    int p22 = input[(y + 1) * width + x + 1];

    output[y * width + x] =
        makeSobelPixel(p00, p01, p02, p10, p12, p20, p21, p22);
}

__global__ void sobelSharedKernel(const unsigned char *input, unsigned char *output,
                                  int width, int height) {
    extern __shared__ unsigned char tile[];

    int tileWidth = blockDim.x + 2;
    int tileHeight = blockDim.y + 2;
    int tileSize = tileWidth * tileHeight;
    int threadId = threadIdx.y * blockDim.x + threadIdx.x;
    int threadCount = blockDim.x * blockDim.y;

    for (int i = threadId; i < tileSize; i += threadCount) {
        int localX = i % tileWidth;
        int localY = i / tileWidth;
        int globalX = blockIdx.x * blockDim.x + localX - 1;
        int globalY = blockIdx.y * blockDim.y + localY - 1;

        if (globalX >= 0 && globalX < width && globalY >= 0 && globalY < height) {
            tile[i] = input[globalY * width + globalX];
        } else {
            tile[i] = 0;
        }
    }

    __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    if (width < 3 || height < 3 || x == 0 || y == 0 || x == width - 1 ||
        y == height - 1) {
        output[y * width + x] = 0;
        return;
    }

    int sx = threadIdx.x + 1;
    int sy = threadIdx.y + 1;

    int p00 = tile[(sy - 1) * tileWidth + sx - 1];
    int p01 = tile[(sy - 1) * tileWidth + sx];
    int p02 = tile[(sy - 1) * tileWidth + sx + 1];
    int p10 = tile[sy * tileWidth + sx - 1];
    int p12 = tile[sy * tileWidth + sx + 1];
    int p20 = tile[(sy + 1) * tileWidth + sx - 1];
    int p21 = tile[(sy + 1) * tileWidth + sx];
    int p22 = tile[(sy + 1) * tileWidth + sx + 1];

    output[y * width + x] =
        makeSobelPixel(p00, p01, p02, p10, p12, p20, p21, p22);
}

template <int BLOCK_SIZE>
__global__ void sobelSharedOptimizedKernel(const unsigned char *input,
                                           unsigned char *output,
                                           int width, int height) {
    constexpr int TILE_WIDTH = BLOCK_SIZE + 2;
    constexpr int TILE_SIZE = TILE_WIDTH * TILE_WIDTH;
    constexpr int THREAD_COUNT = BLOCK_SIZE * BLOCK_SIZE;

    // Static shared memory: the tile size is known at compile time.
    __shared__ int tile[TILE_SIZE];

    int threadId = static_cast<int>(threadIdx.y) * BLOCK_SIZE +
                   static_cast<int>(threadIdx.x);

    // Threads cooperatively load the complete tile, including the halo.
    // For block sizes 8, 16 and 32, each thread loads at most two elements.
#pragma unroll
    for (int i = threadId; i < TILE_SIZE; i += THREAD_COUNT) {
        int localY = i / TILE_WIDTH;
        int localX = i - localY * TILE_WIDTH;

        int globalX = static_cast<int>(blockIdx.x) * BLOCK_SIZE + localX - 1;
        int globalY = static_cast<int>(blockIdx.y) * BLOCK_SIZE + localY - 1;

        int pixel = 0;
        if (globalX >= 0 && globalX < width &&
            globalY >= 0 && globalY < height) {
            pixel = input[globalY * width + globalX];
        }

        tile[i] = pixel;
    }

    // Every thread must reach the barrier before any thread reads the tile.
    __syncthreads();

    int x = static_cast<int>(blockIdx.x) * BLOCK_SIZE +
            static_cast<int>(threadIdx.x);
    int y = static_cast<int>(blockIdx.y) * BLOCK_SIZE +
            static_cast<int>(threadIdx.y);

    if (x >= width || y >= height) {
        return;
    }

    if (width < 3 || height < 3 || x == 0 || y == 0 ||
        x == width - 1 || y == height - 1) {
        output[y * width + x] = 0;
        return;
    }

    int sx = static_cast<int>(threadIdx.x) + 1;
    int sy = static_cast<int>(threadIdx.y) + 1;

    int p00 = tile[(sy - 1) * TILE_WIDTH + sx - 1];
    int p01 = tile[(sy - 1) * TILE_WIDTH + sx];
    int p02 = tile[(sy - 1) * TILE_WIDTH + sx + 1];
    int p10 = tile[sy * TILE_WIDTH + sx - 1];
    int p12 = tile[sy * TILE_WIDTH + sx + 1];
    int p20 = tile[(sy + 1) * TILE_WIDTH + sx - 1];
    int p21 = tile[(sy + 1) * TILE_WIDTH + sx];
    int p22 = tile[(sy + 1) * TILE_WIDTH + sx + 1];

    output[y * width + x] =
        makeSobelPixel(p00, p01, p02, p10, p12, p20, p21, p22);
}

template <int BLOCK_SIZE>
void launchSharedOptimizedKernel(const unsigned char *input,
                                 unsigned char *output, int width, int height,
                                 dim3 grid) {
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);
    sobelSharedOptimizedKernel<BLOCK_SIZE><<<grid, block>>>(
        input, output, width, height);
    checkCuda(cudaGetLastError(), "sobelSharedOptimizedKernel");
}

double median(std::vector<float> values) {
    std::sort(values.begin(), values.end());
    std::size_t middle = values.size() / 2;

    if (values.size() % 2 == 0) {
        return (static_cast<double>(values[middle - 1]) + values[middle]) / 2.0;
    }

    return values[middle];
}

template <typename Function>
double benchmark(Function function, int repeat) {
    constexpr int kWarmupLaunches = 1;
    for (int i = 0; i < kWarmupLaunches; ++i) {
        function();
    }
    checkCuda(cudaDeviceSynchronize(), "warmup synchronization");

    cudaEvent_t start;
    cudaEvent_t stop;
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

int main(int argc, char **argv) {
    Options options = parseOptions(argc, argv);

    if (options.help) {
        printHelp();
        return 0;
    }

    if (options.input.empty() || options.output.empty() ||
        (options.mode != "global" && options.mode != "shared" &&
         options.mode != "shared_opt") ||
        (options.block != 8 && options.block != 16 && options.block != 32) ||
        options.repeat < 1) {
        std::cerr << "Invalid arguments. Use --help.\n";
        return 2;
    }

    int width = 0;
    int height = 0;
    std::vector<unsigned char> hostGray;
    readPngGray(options.input, &width, &height, &hostGray);

    if (!options.grayOutput.empty()) {
        writePngGray(options.grayOutput, width, height, hostGray);
    }

    std::size_t imageSize = static_cast<std::size_t>(width) * height;

    unsigned char *deviceInput = nullptr;
    unsigned char *deviceGlobal = nullptr;
    unsigned char *deviceShared = nullptr;
    unsigned char *deviceSharedOptimized = nullptr;

    checkCuda(cudaMalloc(&deviceInput, imageSize), "cudaMalloc input");
    checkCuda(cudaMalloc(&deviceGlobal, imageSize), "cudaMalloc global output");
    checkCuda(cudaMalloc(&deviceShared, imageSize), "cudaMalloc shared output");
    checkCuda(cudaMalloc(&deviceSharedOptimized, imageSize),
              "cudaMalloc optimized shared output");

    cudaEvent_t transferStart;
    cudaEvent_t transferStop;
    checkCuda(cudaEventCreate(&transferStart), "cudaEventCreate transfer start");
    checkCuda(cudaEventCreate(&transferStop), "cudaEventCreate transfer stop");

    checkCuda(cudaEventRecord(transferStart), "record H2D start");
    checkCuda(cudaMemcpy(deviceInput, hostGray.data(), imageSize, cudaMemcpyHostToDevice),
              "copy grayscale H2D");
    checkCuda(cudaEventRecord(transferStop), "record H2D stop");
    checkCuda(cudaEventSynchronize(transferStop), "sync H2D");

    float h2dMilliseconds = 0.0f;
    checkCuda(cudaEventElapsedTime(&h2dMilliseconds, transferStart, transferStop), "H2D time");

    dim3 block(options.block, options.block);
    dim3 grid((width - 1) / options.block + 1, (height - 1) / options.block + 1);
    std::size_t sharedBytes = static_cast<std::size_t>(options.block + 2) *
                              (options.block + 2) * sizeof(unsigned char);
    std::size_t sharedOptimizedBytes =
        static_cast<std::size_t>(options.block + 2) * (options.block + 2) *
        sizeof(int);

    auto globalLaunch = [&]() {
        sobelGlobalKernel<<<grid, block>>>(deviceInput, deviceGlobal, width, height);
        checkCuda(cudaGetLastError(), "sobelGlobalKernel");
    };

    auto sharedLaunch = [&]() {
        sobelSharedKernel<<<grid, block, sharedBytes>>>(
            deviceInput, deviceShared, width, height);
        checkCuda(cudaGetLastError(), "sobelSharedKernel");
    };

    auto sharedOptimizedLaunch = [&]() {
        if (options.block == 8) {
            launchSharedOptimizedKernel<8>(deviceInput, deviceSharedOptimized,
                                           width, height, grid);
        } else if (options.block == 16) {
            launchSharedOptimizedKernel<16>(deviceInput, deviceSharedOptimized,
                                            width, height, grid);
        } else {
            launchSharedOptimizedKernel<32>(deviceInput, deviceSharedOptimized,
                                            width, height, grid);
        }
    };

    double globalMilliseconds = benchmark(globalLaunch, options.repeat);
    double sharedMilliseconds = benchmark(sharedLaunch, options.repeat);
    double sharedOptimizedMilliseconds =
        benchmark(sharedOptimizedLaunch, options.repeat);

    std::vector<unsigned char> globalOutput(imageSize);
    std::vector<unsigned char> sharedOutput(imageSize);
    std::vector<unsigned char> sharedOptimizedOutput(imageSize);

    checkCuda(cudaMemcpy(globalOutput.data(), deviceGlobal, imageSize,
                         cudaMemcpyDeviceToHost),
              "copy global output D2H");
    checkCuda(cudaMemcpy(sharedOutput.data(), deviceShared, imageSize,
                         cudaMemcpyDeviceToHost),
              "copy shared output D2H");
    checkCuda(cudaMemcpy(sharedOptimizedOutput.data(), deviceSharedOptimized,
                         imageSize, cudaMemcpyDeviceToHost),
              "copy optimized shared output D2H");

    std::size_t sharedMismatchCount = 0;
    std::size_t optimizedMismatchCount = 0;
    int sharedMaxError = 0;
    int optimizedMaxError = 0;

    for (std::size_t i = 0; i < imageSize; ++i) {
        int sharedError = std::abs(static_cast<int>(globalOutput[i]) -
                                   static_cast<int>(sharedOutput[i]));
        int optimizedError =
            std::abs(static_cast<int>(globalOutput[i]) -
                     static_cast<int>(sharedOptimizedOutput[i]));

        if (sharedError != 0) {
            ++sharedMismatchCount;
        }
        if (optimizedError != 0) {
            ++optimizedMismatchCount;
        }
        sharedMaxError = std::max(sharedMaxError, sharedError);
        optimizedMaxError = std::max(optimizedMaxError, optimizedError);
    }

    if (sharedMismatchCount != 0 || optimizedMismatchCount != 0) {
        std::cerr << "Global/shared mismatch: " << sharedMismatchCount
                  << " pixels, max error " << sharedMaxError << '\n';
        std::cerr << "Global/shared_opt mismatch: " << optimizedMismatchCount
                  << " pixels, max error " << optimizedMaxError << '\n';
        return 1;
    }

    std::vector<unsigned char> selected(imageSize);
    const unsigned char *selectedDevice = deviceGlobal;
    if (options.mode == "shared") {
        selectedDevice = deviceShared;
    } else if (options.mode == "shared_opt") {
        selectedDevice = deviceSharedOptimized;
    }

    checkCuda(cudaEventRecord(transferStart), "record D2H start");
    checkCuda(cudaMemcpy(selected.data(), selectedDevice, imageSize,
                         cudaMemcpyDeviceToHost),
              "copy selected output D2H");
    checkCuda(cudaEventRecord(transferStop), "record D2H stop");
    checkCuda(cudaEventSynchronize(transferStop), "sync D2H");

    float d2hMilliseconds = 0.0f;
    checkCuda(cudaEventElapsedTime(&d2hMilliseconds, transferStart, transferStop), "D2H time");

    writePngGray(options.output, width, height, selected);

    std::cout << std::fixed << std::setprecision(4)
              << "Image: " << width << " x " << height << '\n'
              << "Mode written: " << options.mode << '\n'
              << "Block: " << options.block << " x " << options.block << '\n'
              << "Warmup: 1, repeat: " << options.repeat << '\n'
              << "H2D grayscale: " << h2dMilliseconds << " ms\n"
              << "Global kernel: " << globalMilliseconds << " ms\n"
              << "Shared kernel: " << sharedMilliseconds << " ms\n"
              << "Shared optimized kernel: " << sharedOptimizedMilliseconds
              << " ms\n"
              << "D2H selected output: " << d2hMilliseconds << " ms\n"
              << "PNG reading, grayscale conversion and PNG writing are excluded.\n"
              << "Shared memory per block (shared): " << sharedBytes
              << " bytes\n"
              << "Shared memory per block (shared_opt): "
              << sharedOptimizedBytes << " bytes\n"
              << "Global/shared comparison: mismatched pixels="
              << sharedMismatchCount << ", max error=" << sharedMaxError << '\n'
              << "Global/shared_opt comparison: mismatched pixels="
              << optimizedMismatchCount << ", max error=" << optimizedMaxError
              << '\n'
              << "Validation: OK\n";

    checkCuda(cudaEventDestroy(transferStart), "cudaEventDestroy transfer start");
    checkCuda(cudaEventDestroy(transferStop), "cudaEventDestroy transfer stop");
    checkCuda(cudaFree(deviceInput), "cudaFree input");
    checkCuda(cudaFree(deviceGlobal), "cudaFree global output");
    checkCuda(cudaFree(deviceShared), "cudaFree shared output");
    checkCuda(cudaFree(deviceSharedOptimized), "cudaFree optimized shared output");

    return 0;
}
