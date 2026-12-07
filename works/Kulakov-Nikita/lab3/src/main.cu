#include <cuda_runtime.h>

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

#include "../third_party/lodepng.h.inc"

void CheckCuda(cudaError_t error, const char *operation) {
  if (error != cudaSuccess) {
    std::cerr << operation << ": " << cudaGetErrorString(error) << '\n';
    std::exit(1);
  }
}

struct Options {
  std::string input;
  std::string output;
  std::string gray_output;
  std::string mode = "global";
  int block = 16;
  int repeat = 30;
  bool help = false;
};

struct DeviceBuffers {
  unsigned char *input = nullptr;
  unsigned char *global = nullptr;
  unsigned char *shared = nullptr;
  unsigned char *shared_opt = nullptr;
};

struct KernelTimings {
  double global = 0.0;
  double shared = 0.0;
  double shared_opt = 0.0;
};

struct ValidationResults {
  std::size_t shared_mismatches = 0;
  std::size_t shared_opt_mismatches = 0;
  int shared_max_error = 0;
  int shared_opt_max_error = 0;
};

void PrintHelp() {
  std::cout
      << "Usage: ./build/submission --input input.png --output output.png "
         "[options]\n\n"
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

int ParseInt(const char *value, const char *name) {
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

Options ParseOptions(int argc, char **argv) {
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
        options.block = ParseInt(value, "--block");
      } else if (arg == "--repeat") {
        options.repeat = ParseInt(value, "--repeat");
      } else {
        options.gray_output = value;
      }
    } else {
      std::cerr << "Unknown argument: " << arg << '\n';
      std::exit(2);
    }
  }

  return options;
}

bool ValidOptions(const Options &options) {
  bool valid_mode = options.mode == "global" || options.mode == "shared" ||
                    options.mode == "shared_opt";
  bool valid_block =
      options.block == 8 || options.block == 16 || options.block == 32;

  if (options.input.empty() || options.output.empty() || !valid_mode ||
      !valid_block || options.repeat < 1) {
    std::cerr << "Invalid arguments. Use --help.\n";
    return false;
  }

  return true;
}

void ReadPngGray(const std::string &path, int *width, int *height,
                   std::vector<unsigned char> *pixels) {
  std::vector<unsigned char> rgb;
  unsigned png_width = 0;
  unsigned png_height = 0;
  unsigned error =
      lodepng::decode(rgb, png_width, png_height, path, LCT_RGB, 8);

  if (error != 0) {
    std::cerr << "Cannot read PNG " << path << ": "
              << lodepng_error_text(error) << '\n';
    std::exit(2);
  }

  if (png_width == 0 || png_height == 0 ||
      png_width > static_cast<unsigned>(std::numeric_limits<int>::max()) ||
      png_height > static_cast<unsigned>(std::numeric_limits<int>::max())) {
    std::cerr << "Invalid PNG dimensions.\n";
    std::exit(2);
  }

  *width = static_cast<int>(png_width);
  *height = static_cast<int>(png_height);

  const std::size_t pixel_count =
      static_cast<std::size_t>(*width) * static_cast<std::size_t>(*height);
  if (pixel_count > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      rgb.size() != pixel_count * 3) {
    std::cerr << "Invalid PNG pixel buffer size.\n";
    std::exit(2);
  }

  pixels->resize(pixel_count);
  for (std::size_t i = 0; i < pixel_count; ++i) {
    const unsigned int red = rgb[3 * i];
    const unsigned int green = rgb[3 * i + 1];
    const unsigned int blue = rgb[3 * i + 2];
    const unsigned int gray =
        (299 * red + 587 * green + 114 * blue + 500) / 1000;
    (*pixels)[i] = static_cast<unsigned char>(gray);
  }
}

void WritePngGray(const std::string &path, int width, int height,
                    const std::vector<unsigned char> &pixels) {
  lodepng::State state;
  state.encoder.auto_convert = 0;
  state.info_raw.colortype = LCT_GREY;
  state.info_raw.bitdepth = 8;
  state.info_png.color.colortype = LCT_GREY;
  state.info_png.color.bitdepth = 8;
  state.info_png.color.key_defined = 0;

  std::vector<unsigned char> encoded;
  unsigned error = lodepng::encode(
      encoded, pixels, static_cast<unsigned>(width),
      static_cast<unsigned>(height), state);
  if (error == 0) {
    error = lodepng::save_file(encoded, path);
  }
  if (error != 0) {
    std::cerr << "Cannot write PNG " << path << ": "
              << lodepng_error_text(error) << '\n';
    std::exit(1);
  }
}

__device__ unsigned char MakeSobelPixel(int p00, int p01, int p02, int p10,
                                          int p12, int p20, int p21, int p22) {
  int gx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;
  int gy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;
  int magnitude_squared = gx * gx + gy * gy;

  if (magnitude_squared >= 255 * 255) {
    return 255;
  }

  float magnitude = sqrtf(static_cast<float>(magnitude_squared));
  int value = static_cast<int>(floorf(magnitude + 0.5f));
  return static_cast<unsigned char>(value);
}

__device__ bool IsBorderPixel(int x, int y, int width, int height) {
  return width < 3 || height < 3 || x == 0 || y == 0 || x == width - 1 ||
         y == height - 1;
}

__global__ void SobelGlobalKernel(const unsigned char *input,
                                    unsigned char *output, int width,
                                    int height) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  if (x >= width || y >= height) {
    return;
  }
  if (IsBorderPixel(x, y, width, height)) {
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
      MakeSobelPixel(p00, p01, p02, p10, p12, p20, p21, p22);
}

__device__ void LoadSharedTile(const unsigned char *input, int width,
                                 int height, int tile_width, int tile_size,
                                 unsigned char *tile) {
  int thread_id = threadIdx.y * blockDim.x + threadIdx.x;
  int thread_count = blockDim.x * blockDim.y;

  for (int i = thread_id; i < tile_size; i += thread_count) {
    int local_x = i % tile_width;
    int local_y = i / tile_width;
    int global_x = blockIdx.x * blockDim.x + local_x - 1;
    int global_y = blockIdx.y * blockDim.y + local_y - 1;

    if (global_x >= 0 && global_x < width && global_y >= 0 &&
        global_y < height) {
      tile[i] = input[global_y * width + global_x];
    } else {
      tile[i] = 0;
    }
  }
}

__device__ unsigned char CalculateSharedPixel(const unsigned char *tile,
                                                int tile_width, int sx,
                                                int sy) {
  int p00 = tile[(sy - 1) * tile_width + sx - 1];
  int p01 = tile[(sy - 1) * tile_width + sx];
  int p02 = tile[(sy - 1) * tile_width + sx + 1];
  int p10 = tile[sy * tile_width + sx - 1];
  int p12 = tile[sy * tile_width + sx + 1];
  int p20 = tile[(sy + 1) * tile_width + sx - 1];
  int p21 = tile[(sy + 1) * tile_width + sx];
  int p22 = tile[(sy + 1) * tile_width + sx + 1];

  return MakeSobelPixel(p00, p01, p02, p10, p12, p20, p21, p22);
}

__global__ void SobelSharedKernel(const unsigned char *input,
                                    unsigned char *output, int width,
                                    int height) {
  extern __shared__ unsigned char tile[];
  int tile_width = blockDim.x + 2;
  int tile_height = blockDim.y + 2;
  int tile_size = tile_width * tile_height;

  LoadSharedTile(input, width, height, tile_width, tile_size, tile);
  __syncthreads();

  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  if (IsBorderPixel(x, y, width, height)) {
    output[y * width + x] = 0;
    return;
  }

  int sx = threadIdx.x + 1;
  int sy = threadIdx.y + 1;
  output[y * width + x] = CalculateSharedPixel(tile, tile_width, sx, sy);
}

template <int block_size>
__device__ void LoadOptimizedTile(const unsigned char *input, int width,
                                    int height, int *tile) {
  constexpr int tile_width = block_size + 2;
  constexpr int tile_size = tile_width * tile_width;
  constexpr int thread_count = block_size * block_size;
  int thread_id = static_cast<int>(threadIdx.y) * block_size +
                  static_cast<int>(threadIdx.x);

#pragma unroll
  for (int i = thread_id; i < tile_size; i += thread_count) {
    int local_y = i / tile_width;
    int local_x = i - local_y * tile_width;
    int global_x = static_cast<int>(blockIdx.x) * block_size + local_x - 1;
    int global_y = static_cast<int>(blockIdx.y) * block_size + local_y - 1;
    int pixel = 0;

    if (global_x >= 0 && global_x < width && global_y >= 0 &&
        global_y < height) {
      pixel = input[global_y * width + global_x];
    }
    tile[i] = pixel;
  }
}

template <int block_size>
__device__ unsigned char CalculateOptimizedPixel(const int *tile, int sx,
                                                   int sy) {
  constexpr int tile_width = block_size + 2;
  int p00 = tile[(sy - 1) * tile_width + sx - 1];
  int p01 = tile[(sy - 1) * tile_width + sx];
  int p02 = tile[(sy - 1) * tile_width + sx + 1];
  int p10 = tile[sy * tile_width + sx - 1];
  int p12 = tile[sy * tile_width + sx + 1];
  int p20 = tile[(sy + 1) * tile_width + sx - 1];
  int p21 = tile[(sy + 1) * tile_width + sx];
  int p22 = tile[(sy + 1) * tile_width + sx + 1];

  return MakeSobelPixel(p00, p01, p02, p10, p12, p20, p21, p22);
}

template <int block_size>
__global__ void SobelSharedOptimizedKernel(const unsigned char *input,
                                              unsigned char *output, int width,
                                              int height) {
  constexpr int tile_width = block_size + 2;
  constexpr int tile_size = tile_width * tile_width;
  __shared__ int tile[tile_size];

  LoadOptimizedTile<block_size>(input, width, height, tile);
  __syncthreads();

  int x = static_cast<int>(blockIdx.x) * block_size +
          static_cast<int>(threadIdx.x);
  int y = static_cast<int>(blockIdx.y) * block_size +
          static_cast<int>(threadIdx.y);
  if (x >= width || y >= height) {
    return;
  }
  if (IsBorderPixel(x, y, width, height)) {
    output[y * width + x] = 0;
    return;
  }

  int sx = static_cast<int>(threadIdx.x) + 1;
  int sy = static_cast<int>(threadIdx.y) + 1;
  output[y * width + x] = CalculateOptimizedPixel<block_size>(tile, sx, sy);
}

template <int block_size>
void LaunchSharedOptimizedKernel(const unsigned char *input,
                                    unsigned char *output, int width,
                                    int height, dim3 grid) {
  dim3 block(block_size, block_size);
  SobelSharedOptimizedKernel<block_size>
      <<<grid, block>>>(input, output, width, height);
  CheckCuda(cudaGetLastError(), "SobelSharedOptimizedKernel");
}

double Median(std::vector<float> values) {
  std::sort(values.begin(), values.end());
  std::size_t middle = values.size() / 2;
  if (values.size() % 2 == 0) {
    return (static_cast<double>(values[middle - 1]) + values[middle]) / 2.0;
  }
  return values[middle];
}

template <typename Function>
double Benchmark(Function function, int repeat) {
  constexpr int warmup_launches = 1;
  for (int i = 0; i < warmup_launches; ++i) {
    function();
  }
  CheckCuda(cudaDeviceSynchronize(), "warmup synchronization");

  cudaEvent_t start;
  cudaEvent_t stop;
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate start");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate stop");

  std::vector<float> times;
  times.reserve(repeat);
  for (int i = 0; i < repeat; ++i) {
    CheckCuda(cudaEventRecord(start), "cudaEventRecord start");
    function();
    CheckCuda(cudaEventRecord(stop), "cudaEventRecord stop");
    CheckCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");

    float milliseconds = 0.0f;
    CheckCuda(cudaEventElapsedTime(&milliseconds, start, stop),
               "cudaEventElapsedTime");
    times.push_back(milliseconds);
  }

  CheckCuda(cudaEventDestroy(start), "cudaEventDestroy start");
  CheckCuda(cudaEventDestroy(stop), "cudaEventDestroy stop");
  return Median(times);
}

void AllocateDeviceBuffers(DeviceBuffers *device, std::size_t image_size) {
  CheckCuda(cudaMalloc(&device->input, image_size), "cudaMalloc input");
  CheckCuda(cudaMalloc(&device->global, image_size), "cudaMalloc global");
  CheckCuda(cudaMalloc(&device->shared, image_size), "cudaMalloc shared");
  CheckCuda(cudaMalloc(&device->shared_opt, image_size),
             "cudaMalloc shared_opt");
}

void FreeDeviceBuffers(DeviceBuffers *device) {
  CheckCuda(cudaFree(device->input), "cudaFree input");
  CheckCuda(cudaFree(device->global), "cudaFree global");
  CheckCuda(cudaFree(device->shared), "cudaFree shared");
  CheckCuda(cudaFree(device->shared_opt), "cudaFree shared_opt");
}

float CopyInputToDevice(const std::vector<unsigned char> &host_gray,
                           std::size_t image_size,
                           unsigned char *device_input) {
  cudaEvent_t start;
  cudaEvent_t stop;
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate H2D start");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate H2D stop");
  CheckCuda(cudaEventRecord(start), "record H2D start");
  CheckCuda(cudaMemcpy(device_input, host_gray.data(), image_size,
                        cudaMemcpyHostToDevice),
             "copy grayscale H2D");
  CheckCuda(cudaEventRecord(stop), "record H2D stop");
  CheckCuda(cudaEventSynchronize(stop), "sync H2D");

  float milliseconds = 0.0f;
  CheckCuda(cudaEventElapsedTime(&milliseconds, start, stop), "H2D time");
  CheckCuda(cudaEventDestroy(start), "destroy H2D start");
  CheckCuda(cudaEventDestroy(stop), "destroy H2D stop");
  return milliseconds;
}

KernelTimings RunKernels(const Options &options, const DeviceBuffers &device,
                          int width, int height, std::size_t *shared_bytes,
                          std::size_t *shared_opt_bytes) {
  dim3 block(options.block, options.block);
  dim3 grid((width - 1) / options.block + 1,
            (height - 1) / options.block + 1);
  *shared_bytes = static_cast<std::size_t>(options.block + 2) *
                  (options.block + 2) * sizeof(unsigned char);
  *shared_opt_bytes = static_cast<std::size_t>(options.block + 2) *
                      (options.block + 2) * sizeof(int);

  auto global_launch = [&]() {
    SobelGlobalKernel<<<grid, block>>>(device.input, device.global, width,
                                         height);
    CheckCuda(cudaGetLastError(), "SobelGlobalKernel");
  };
  auto shared_launch = [&]() {
    SobelSharedKernel<<<grid, block, *shared_bytes>>>(device.input,
                                                        device.shared, width,
                                                        height);
    CheckCuda(cudaGetLastError(), "SobelSharedKernel");
  };
  auto shared_opt_launch = [&]() {
    if (options.block == 8) {
      LaunchSharedOptimizedKernel<8>(device.input, device.shared_opt, width,
                                        height, grid);
    } else if (options.block == 16) {
      LaunchSharedOptimizedKernel<16>(device.input, device.shared_opt, width,
                                         height, grid);
    } else {
      LaunchSharedOptimizedKernel<32>(device.input, device.shared_opt, width,
                                         height, grid);
    }
  };

  KernelTimings timings;
  timings.global = Benchmark(global_launch, options.repeat);
  timings.shared = Benchmark(shared_launch, options.repeat);
  timings.shared_opt = Benchmark(shared_opt_launch, options.repeat);
  return timings;
}

void CopyDeviceOutputs(const DeviceBuffers &device, std::size_t image_size,
                         std::vector<unsigned char> *global_output,
                         std::vector<unsigned char> *shared_output,
                         std::vector<unsigned char> *shared_opt_output) {
  global_output->resize(image_size);
  shared_output->resize(image_size);
  shared_opt_output->resize(image_size);
  CheckCuda(cudaMemcpy(global_output->data(), device.global, image_size,
                        cudaMemcpyDeviceToHost),
             "copy global output D2H");
  CheckCuda(cudaMemcpy(shared_output->data(), device.shared, image_size,
                        cudaMemcpyDeviceToHost),
             "copy shared output D2H");
  CheckCuda(cudaMemcpy(shared_opt_output->data(), device.shared_opt,
                        image_size, cudaMemcpyDeviceToHost),
             "copy shared_opt output D2H");
}

ValidationResults CompareOutputs(
    const std::vector<unsigned char> &global_output,
    const std::vector<unsigned char> &shared_output,
    const std::vector<unsigned char> &shared_opt_output) {
  ValidationResults result;
  for (std::size_t i = 0; i < global_output.size(); ++i) {
    int shared_error = std::abs(static_cast<int>(global_output[i]) -
                                static_cast<int>(shared_output[i]));
    int shared_opt_error = std::abs(static_cast<int>(global_output[i]) -
                                    static_cast<int>(shared_opt_output[i]));
    if (shared_error != 0) {
      ++result.shared_mismatches;
    }
    if (shared_opt_error != 0) {
      ++result.shared_opt_mismatches;
    }
    result.shared_max_error = std::max(result.shared_max_error, shared_error);
    result.shared_opt_max_error =
        std::max(result.shared_opt_max_error, shared_opt_error);
  }
  return result;
}

const unsigned char *SelectDeviceOutput(const Options &options,
                                          const DeviceBuffers &device) {
  if (options.mode == "shared") {
    return device.shared;
  }
  if (options.mode == "shared_opt") {
    return device.shared_opt;
  }
  return device.global;
}

float CopySelectedOutput(const unsigned char *selected_device,
                           std::size_t image_size,
                           std::vector<unsigned char> *selected) {
  selected->resize(image_size);
  cudaEvent_t start;
  cudaEvent_t stop;
  CheckCuda(cudaEventCreate(&start), "cudaEventCreate D2H start");
  CheckCuda(cudaEventCreate(&stop), "cudaEventCreate D2H stop");
  CheckCuda(cudaEventRecord(start), "record D2H start");
  CheckCuda(cudaMemcpy(selected->data(), selected_device, image_size,
                        cudaMemcpyDeviceToHost),
             "copy selected output D2H");
  CheckCuda(cudaEventRecord(stop), "record D2H stop");
  CheckCuda(cudaEventSynchronize(stop), "sync D2H");

  float milliseconds = 0.0f;
  CheckCuda(cudaEventElapsedTime(&milliseconds, start, stop), "D2H time");
  CheckCuda(cudaEventDestroy(start), "destroy D2H start");
  CheckCuda(cudaEventDestroy(stop), "destroy D2H stop");
  return milliseconds;
}

void PrintResults(const Options &options, int width, int height,
                   float h2d_ms, const KernelTimings &kernel_ms, float d2h_ms,
                   std::size_t shared_bytes, std::size_t shared_opt_bytes,
                   const ValidationResults &validation) {
  std::cout << std::fixed << std::setprecision(4)
            << "Image: " << width << " x " << height << '\n'
            << "Mode written: " << options.mode << '\n'
            << "Block: " << options.block << " x " << options.block << '\n'
            << "Warmup: 1, repeat: " << options.repeat << '\n'
            << "H2D grayscale: " << h2d_ms << " ms\n"
            << "Global kernel: " << kernel_ms.global << " ms\n"
            << "Shared kernel: " << kernel_ms.shared << " ms\n"
            << "Shared optimized kernel: " << kernel_ms.shared_opt << " ms\n"
            << "D2H selected output: " << d2h_ms << " ms\n"
            << "PNG reading, grayscale conversion and PNG writing are excluded.\n"
            << "Shared memory per block (shared): " << shared_bytes
            << " bytes\n"
            << "Shared memory per block (shared_opt): " << shared_opt_bytes
            << " bytes\n"
            << "Global/shared comparison: mismatched pixels="
            << validation.shared_mismatches
            << ", max error=" << validation.shared_max_error << '\n'
            << "Global/shared_opt comparison: mismatched pixels="
            << validation.shared_opt_mismatches
            << ", max error=" << validation.shared_opt_max_error << '\n'
            << "Validation: OK\n";
}

int RunSubmission(const Options &options) {
  int width = 0;
  int height = 0;
  std::vector<unsigned char> host_gray;
  ReadPngGray(options.input, &width, &height, &host_gray);
  if (!options.gray_output.empty()) {
    WritePngGray(options.gray_output, width, height, host_gray);
  }

  const std::size_t image_size = static_cast<std::size_t>(width) * height;
  DeviceBuffers device;
  AllocateDeviceBuffers(&device, image_size);
  float h2d_ms = CopyInputToDevice(host_gray, image_size, device.input);

  std::size_t shared_bytes = 0;
  std::size_t shared_opt_bytes = 0;
  KernelTimings kernel_ms = RunKernels(options, device, width, height,
                                        &shared_bytes, &shared_opt_bytes);

  std::vector<unsigned char> global_output;
  std::vector<unsigned char> shared_output;
  std::vector<unsigned char> shared_opt_output;
  CopyDeviceOutputs(device, image_size, &global_output, &shared_output,
                     &shared_opt_output);
  ValidationResults validation =
      CompareOutputs(global_output, shared_output, shared_opt_output);

  if (validation.shared_mismatches != 0 ||
      validation.shared_opt_mismatches != 0) {
    std::cerr << "Global/shared mismatch: " << validation.shared_mismatches
              << " pixels, max error " << validation.shared_max_error << '\n';
    std::cerr << "Global/shared_opt mismatch: "
              << validation.shared_opt_mismatches
              << " pixels, max error " << validation.shared_opt_max_error
              << '\n';
    FreeDeviceBuffers(&device);
    return 1;
  }

  std::vector<unsigned char> selected;
  float d2h_ms = CopySelectedOutput(
      SelectDeviceOutput(options, device), image_size, &selected);
  WritePngGray(options.output, width, height, selected);
  PrintResults(options, width, height, h2d_ms, kernel_ms, d2h_ms,
                shared_bytes, shared_opt_bytes, validation);
  FreeDeviceBuffers(&device);
  return 0;
}

int main(int argc, char **argv) {
  Options options = ParseOptions(argc, argv);
  if (options.help) {
    PrintHelp();
    return 0;
  }
  if (!ValidOptions(options)) {
    return 2;
  }
  return RunSubmission(options);
}
