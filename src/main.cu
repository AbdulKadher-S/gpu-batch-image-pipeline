// GPU batch image pipeline: NPP Gaussian blur + custom CUDA Sobel kernel.

#include <cuda_runtime.h>
#include <npp.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "../third_party/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "../third_party/stb_image_write.h"

namespace fs = std::filesystem;

#define CUDA_CHECK(call)                                                  \
  do {                                                                    \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
      std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at "    \
                << __FILE__ << ":" << __LINE__ << std::endl;              \
      std::exit(EXIT_FAILURE);                                            \
    }                                                                     \
  } while (0)

#define NPP_CHECK(call)                                                   \
  do {                                                                    \
    NppStatus status = (call);                                            \
    if (status != NPP_SUCCESS) {                                          \
      std::cerr << "NPP error " << status << " at " << __FILE__ << ":"    \
                << __LINE__ << std::endl;                                 \
      std::exit(EXIT_FAILURE);                                            \
    }                                                                     \
  } while (0)

struct Options {
  std::string input_dir = "data/input";
  std::string output_dir = "data/output";
  int max_images = 1000;
  bool blur = true;
};

// Computes Sobel gradient magnitude; one thread per pixel.
__global__ void SobelKernel(const Npp8u* in, Npp8u* out, int width,
                            int height, int step) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  auto at = [&](int xx, int yy) -> int {
    xx = min(max(xx, 0), width - 1);
    yy = min(max(yy, 0), height - 1);
    return in[yy * step + xx];
  };

  int gx = -at(x - 1, y - 1) + at(x + 1, y - 1) - 2 * at(x - 1, y) +
           2 * at(x + 1, y) - at(x - 1, y + 1) + at(x + 1, y + 1);
  int gy = -at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1) +
           at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1);
  int mag = static_cast<int>(sqrtf(static_cast<float>(gx * gx + gy * gy)));
  out[y * step + x] = static_cast<Npp8u>(min(mag, 255));
}

Options ParseArgs(int argc, char** argv) {
  Options opts;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--input" && i + 1 < argc) {
      opts.input_dir = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      opts.output_dir = argv[++i];
    } else if (arg == "--max-images" && i + 1 < argc) {
      opts.max_images = std::atoi(argv[++i]);
    } else if (arg == "--no-blur") {
      opts.blur = false;
    } else if (arg == "--help") {
      std::cout << "Usage: pipeline [--input DIR] [--output DIR] "
                   "[--max-images N] [--no-blur]\n";
      std::exit(0);
    } else {
      std::cerr << "Unknown argument: " << arg << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }
  return opts;
}

// Processes one image on the GPU. Returns false if loading fails.
bool ProcessImage(const fs::path& path, const Options& opts) {
  int width = 0, height = 0, channels = 0;
  unsigned char* host = stbi_load(path.string().c_str(), &width, &height,
                                  &channels, 1);  // force grayscale
  if (host == nullptr) return false;

  int step = 0;
  Npp8u* d_src = nppiMalloc_8u_C1(width, height, &step);
  Npp8u* d_blur = nppiMalloc_8u_C1(width, height, &step);
  Npp8u* d_edge = nppiMalloc_8u_C1(width, height, &step);

  CUDA_CHECK(cudaMemcpy2D(d_src, step, host, width, width, height,
                          cudaMemcpyHostToDevice));

  NppiSize size = {width, height};
  NppiPoint offset = {0, 0};
  const Npp8u* sobel_input = d_src;
  if (opts.blur) {
    NppStreamContext ctx;
    ctx = NppStreamContext();
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    ctx.hStream = 0;
    ctx.nCudaDeviceId = dev;
    CUDA_CHECK(cudaDeviceGetAttribute(&ctx.nMultiProcessorCount,
                                      cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&ctx.nMaxThreadsPerMultiProcessor,
                                      cudaDevAttrMaxThreadsPerMultiProcessor,
                                      dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&ctx.nMaxThreadsPerBlock,
                                      cudaDevAttrMaxThreadsPerBlock, dev));
    int shared = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&shared,
                                      cudaDevAttrMaxSharedMemoryPerBlock,
                                      dev));
    ctx.nSharedMemPerBlock = static_cast<size_t>(shared);
    CUDA_CHECK(cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMajor,
                                      cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&ctx.nCudaDevAttrComputeCapabilityMinor,
                                      cudaDevAttrComputeCapabilityMinor, dev));
    ctx.nStreamFlags = 0;
    NPP_CHECK(nppiFilterGaussBorder_8u_C1R_Ctx(
        d_src, step, size, offset, d_blur, step, size, NPP_MASK_SIZE_5_X_5,
        NPP_BORDER_REPLICATE, ctx));
    sobel_input = d_blur;
  }

  dim3 block(16, 16);
  dim3 grid((width + block.x - 1) / block.x,
            (height + block.y - 1) / block.y);
  SobelKernel<<<grid, block>>>(sobel_input, d_edge, width, height, step);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<unsigned char> result(static_cast<size_t>(width) * height);
  CUDA_CHECK(cudaMemcpy2D(result.data(), width, d_edge, step, width, height,
                          cudaMemcpyDeviceToHost));

  fs::path out_path =
      fs::path(opts.output_dir) / (path.stem().string() + "_edges.png");
  stbi_write_png(out_path.string().c_str(), width, height, 1, result.data(),
                 width);

  nppiFree(d_src);
  nppiFree(d_blur);
  nppiFree(d_edge);
  stbi_image_free(host);
  return true;
}

int main(int argc, char** argv) {
  Options opts = ParseArgs(argc, argv);
  fs::create_directories(opts.output_dir);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::cout << "GPU: " << prop.name << std::endl;

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));

  int count = 0;
  for (const auto& entry : fs::directory_iterator(opts.input_dir)) {
    if (count >= opts.max_images) break;
    if (!entry.is_regular_file()) continue;
    if (ProcessImage(entry.path(), opts)) {
      ++count;
      if (count % 25 == 0) std::cout << "Processed " << count << std::endl;
    }
  }

  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
  std::cout << "Done: " << count << " images in " << ms << " ms ("
            << (count > 0 ? ms / count : 0.0f) << " ms/image)" << std::endl;
  return 0;
}
