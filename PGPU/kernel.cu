#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <vector>
#include <iostream>
#include <iomanip>

// Macro for checking CUDA API errors
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = call;                                                \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// Kernel dimensions (odd number: e.g., 3x3, 5x5, 7x7)
#define FILTER_RADIUS 2
#define FILTER_SIZE   (2 * FILTER_RADIUS + 1) // 5x5 Gaussian-like filter
#define BLOCK_SIZE    16

// ---------------------------------------------------------------------------
// Utility: Create a normalized 5x5 Gaussian Blur filter
// ---------------------------------------------------------------------------
void initGaussianFilter(float* filter, int radius, float sigma) {
    int size = 2 * radius + 1;
    float sum = 0.0f;
    for (int y = -radius; y <= radius; y++) {
        for (int x = -radius; x <= radius; x++) {
            float val = expf(-(x * x + y * y) / (2.0f * sigma * sigma));
            filter[(y + radius) * size + (x + radius)] = val;
            sum += val;
        }
    }
    for (int i = 0; i < size * size; i++) {
        filter[i] /= sum;
    }
}

// ---------------------------------------------------------------------------
// Utility: Generate a deterministic synthetic grayscale image (0.0f - 255.0f)
// ---------------------------------------------------------------------------
void generateSyntheticImage(float* img, int width, int height) {
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float val = 127.5f * (0.5f + 0.5f * sinf(x * 0.05f) * cosf(y * 0.05f));
            if (((x / 32) + (y / 32)) % 2 == 0) val += 50.0f;
            if (val > 255.0f) val = 255.0f;
            img[y * width + x] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. CPU Baseline: Single-threaded 2D Convolution (Zero-padding boundary)
// ---------------------------------------------------------------------------
void conv2D_CPU(const float* input, float* output, const float* filter,
    int width, int height, int radius) {
    int fSize = 2 * radius + 1;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            float sum = 0.0f;
            for (int ky = -radius; ky <= radius; ky++) {
                for (int kx = -radius; kx <= radius; kx++) {
                    int iy = y + ky;
                    int ix = x + kx;
                    if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
                        float pixel = input[iy * width + ix];
                        float coeff = filter[(ky + radius) * fSize + (kx + radius)];
                        sum += pixel * coeff;
                    }
                }
            }
            output[y * width + x] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. GPU Naive Implementation: Direct global memory accesses per thread
// ---------------------------------------------------------------------------
__global__ void conv2D_NaiveGPU(const float* input, float* output, const float* filter,
    int width, int height, int radius) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int fSize = 2 * radius + 1;
    float sum = 0.0f;

    for (int ky = -radius; ky <= radius; ky++) {
        for (int kx = -radius; kx <= radius; kx++) {
            int iy = y + ky;
            int ix = x + kx;
            if (iy >= 0 && iy < height && ix >= 0 && ix < width) {
                float pixel = input[iy * width + ix];
                float coeff = filter[(ky + radius) * fSize + (kx + radius)];
                sum += pixel * coeff;
            }
        }
    }
    output[y * width + x] = sum;
}

// ---------------------------------------------------------------------------
// Correctness Check: Maximum absolute error between CPU and GPU results
// ---------------------------------------------------------------------------
float verifyResult(const float* cpuOut, const float* gpuOut, int size) {
    float maxErr = 0.0f;
    for (int i = 0; i < size; i++) {
        float err = fabsf(cpuOut[i] - gpuOut[i]);
        if (err > maxErr) maxErr = err;
    }
    return maxErr;
}

// ---------------------------------------------------------------------------
// Hardware Info Printer
// ---------------------------------------------------------------------------
void printDeviceInfo() {
    int deviceId = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));
    printf("============================================================\n");
    printf("GPU Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Streaming Multiprocessors (SMs): %d\n", prop.multiProcessorCount);
    printf("Max Threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
    printf("Max Resident Threads (Device): %d\n",
        prop.multiProcessorCount * prop.maxThreadsPerMultiProcessor);
    printf("Total Global Memory: %.2f GB\n",
        (float)prop.totalGlobalMem / (1024.0f * 1024.0f * 1024.0f));
    printf("Shared Memory per Block: %zu KB\n", prop.sharedMemPerBlock / 1024);
    printf("============================================================\n\n");
}

// ---------------------------------------------------------------------------
// Main Benchmark Runner
// ---------------------------------------------------------------------------
int main() {
    printDeviceInfo();

    std::vector<std::pair<int, int>> sizes = {
        // Small & classic resolutions
        {256, 256},       // ~0.25 MB per buffer
        {512, 512},       // ~1.00 MB per buffer
        {768, 768},       // ~2.25 MB per buffer
        {1024, 1024},     // ~4.00 MB per buffer
        {1536, 1536},     // ~9.00 MB per buffer
        {2048, 2048},     // ~16.00 MB per buffer
        {3072, 3072},     // ~36.00 MB per buffer
        {4096, 4096},     // ~64.00 MB per buffer
        {6144, 6144},     // ~144.00 MB per buffer

        // Large & ultra-high resolutions
        {8192, 8192},     // ~256.00 MB per buffer (~512 MB VRAM for in+out)
        {10240, 10240},   // ~400.00 MB per buffer (~800 MB VRAM)
        {12288, 12288},   // ~576.00 MB per buffer (~1.15 GB VRAM)
        {14336, 14336},   // ~784.00 MB per buffer (~1.57 GB VRAM)
        {16384, 16384},   // ~1.00 GB per buffer   (~2.00 GB VRAM)
        {18432, 18432},   // ~1.27 GB per buffer   (~2.53 GB VRAM)
        {20480, 20480}    // ~1.56 GB per buffer   (~3.13 GB VRAM - near 4 GB limit)
    };

    const int filterBytes = FILTER_SIZE * FILTER_SIZE * sizeof(float);
    float h_filter[FILTER_SIZE * FILTER_SIZE];
    initGaussianFilter(h_filter, FILTER_RADIUS, 1.5f);

    float* d_filter = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_filter, filterBytes));
    CUDA_CHECK(cudaMemcpy(d_filter, h_filter, filterBytes, cudaMemcpyHostToDevice));

    // Open results.csv for writing
    FILE* csvFile = fopen("results.csv", "w");
    if (!csvFile) {
        fprintf(stderr, "Failed to create results.csv\n");
        CUDA_CHECK(cudaFree(d_filter));
        return EXIT_FAILURE;
    }

    const char* header = "Resolution,Pixels,CPU_ms,GPU_H2D_ms,GPU_Kernel_ms,GPU_D2H_ms,"
        "GPU_Total_ms,Transfer_Frac_pct,Speedup_Kernel,Speedup_E2E,MaxErr\n";
    printf("%s", header);
    fprintf(csvFile, "%s", header);

    for (const auto& sz : sizes) {
        int width = sz.first;
        int height = sz.second;
        int numPixels = width * height;
        size_t imgBytes = (size_t)numPixels * sizeof(float);

        float* h_input = (float*)malloc(imgBytes);
        float* h_cpuOut = (float*)malloc(imgBytes);
        float* h_gpuOut = (float*)malloc(imgBytes);
        if (!h_input || !h_cpuOut || !h_gpuOut) {
            fprintf(stderr, "Host memory allocation failed for %dx%d\n", width, height);
            fclose(csvFile);
            exit(EXIT_FAILURE);
        }

        generateSyntheticImage(h_input, width, height);

        // ---- CPU Baseline ----
        auto tStartCPU = std::chrono::high_resolution_clock::now();
        conv2D_CPU(h_input, h_cpuOut, h_filter, width, height, FILTER_RADIUS);
        auto tEndCPU = std::chrono::high_resolution_clock::now();
        double cpuMs = std::chrono::duration<double, std::milli>(tEndCPU - tStartCPU).count();

        // ---- Allocate GPU memory ----
        float* d_input = nullptr, * d_output = nullptr;
        CUDA_CHECK(cudaMalloc((void**)&d_input, imgBytes));
        CUDA_CHECK(cudaMalloc((void**)&d_output, imgBytes));

        cudaEvent_t evStartH2D, evEndH2D, evStartKern, evEndKern, evStartD2H, evEndD2H;
        CUDA_CHECK(cudaEventCreate(&evStartH2D));
        CUDA_CHECK(cudaEventCreate(&evEndH2D));
        CUDA_CHECK(cudaEventCreate(&evStartKern));
        CUDA_CHECK(cudaEventCreate(&evEndKern));
        CUDA_CHECK(cudaEventCreate(&evStartD2H));
        CUDA_CHECK(cudaEventCreate(&evEndD2H));

        dim3 block(BLOCK_SIZE, BLOCK_SIZE);
        dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

        // Warm-up run
        CUDA_CHECK(cudaMemcpy(d_input, h_input, imgBytes, cudaMemcpyHostToDevice));
        conv2D_NaiveGPU << <grid, block >> > (d_input, d_output, d_filter, width, height, FILTER_RADIUS);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Timed run: H2D
        CUDA_CHECK(cudaEventRecord(evStartH2D));
        CUDA_CHECK(cudaMemcpy(d_input, h_input, imgBytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(evEndH2D));

        // Timed run: Kernel
        CUDA_CHECK(cudaEventRecord(evStartKern));
        conv2D_NaiveGPU << <grid, block >> > (d_input, d_output, d_filter, width, height, FILTER_RADIUS);
        CUDA_CHECK(cudaEventRecord(evEndKern));
        CUDA_CHECK(cudaGetLastError());

        // Timed run: D2H
        CUDA_CHECK(cudaEventRecord(evStartD2H));
        CUDA_CHECK(cudaMemcpy(h_gpuOut, d_output, imgBytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(evEndD2H));

        CUDA_CHECK(cudaEventSynchronize(evEndD2H));

        float h2dMs = 0, kernMs = 0, d2hMs = 0;
        CUDA_CHECK(cudaEventElapsedTime(&h2dMs, evStartH2D, evEndH2D));
        CUDA_CHECK(cudaEventElapsedTime(&kernMs, evStartKern, evEndKern));
        CUDA_CHECK(cudaEventElapsedTime(&d2hMs, evStartD2H, evEndD2H));

        float gpuTotalMs = h2dMs + kernMs + d2hMs;
        float transferFrac = 100.0f * (h2dMs + d2hMs) / gpuTotalMs;
        double speedupKernel = cpuMs / kernMs;
        double speedupE2E = cpuMs / gpuTotalMs;
        float maxErr = verifyResult(h_cpuOut, h_gpuOut, numPixels);

        printf("%dx%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f,%.6f\n",
            width, height, numPixels, cpuMs, h2dMs, kernMs, d2hMs,
            gpuTotalMs, transferFrac, speedupKernel, speedupE2E, maxErr);

        fprintf(csvFile, "%dx%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f,%.6f\n",
            width, height, numPixels, cpuMs, h2dMs, kernMs, d2hMs,
            gpuTotalMs, transferFrac, speedupKernel, speedupE2E, maxErr);

        CUDA_CHECK(cudaEventDestroy(evStartH2D));
        CUDA_CHECK(cudaEventDestroy(evEndH2D));
        CUDA_CHECK(cudaEventDestroy(evStartKern));
        CUDA_CHECK(cudaEventDestroy(evEndKern));
        CUDA_CHECK(cudaEventDestroy(evStartD2H));
        CUDA_CHECK(cudaEventDestroy(evEndD2H));
        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));
        free(h_input);
        free(h_cpuOut);
        free(h_gpuOut);
    }

    fclose(csvFile);
    printf("\nSaved benchmark results to results.csv\n");

    CUDA_CHECK(cudaFree(d_filter));
    return 0;
}