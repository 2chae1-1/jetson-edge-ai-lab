#include <cuda_runtime.h>

#include <array>
#include <cstdio>

namespace {

constexpr int kSize = 1025;
constexpr int kThreadsPerBlock = 256;
using Vector = std::array<int, kSize>;
constexpr std::size_t kBytes = kSize * sizeof(int);

bool check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %s (%d)\n", operation,
                 cudaGetErrorString(status), static_cast<int>(status));
    return false;
}

__global__ void vector_add(const int* a, const int* b, int* result, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        result[i] = a[i] + b[i];
    }
}

bool run_vector_add(int* device_buffer) {
    Vector a, b, result;
    for (int i = 0; i < kSize; ++i) {
        a[i] = i;
        b[i] = 2 * i;
    }

    // Divide one device allocation into two inputs and one output.
    int* device_a = device_buffer;
    int* device_b = device_a + kSize;
    int* device_result = device_b + kSize;
    if (!check_cuda(cudaMemcpy(device_a, a.data(), kBytes, cudaMemcpyHostToDevice),
                    "cudaMemcpy host to device (a)") ||
        !check_cuda(cudaMemcpy(device_b, b.data(), kBytes, cudaMemcpyHostToDevice),
                    "cudaMemcpy host to device (b)")) {
        return false;
    }

    constexpr int kBlocks = (kSize + kThreadsPerBlock - 1) / kThreadsPerBlock;
    vector_add<<<kBlocks, kThreadsPerBlock>>>(device_a, device_b, device_result, kSize);
    if (!check_cuda(cudaGetLastError(), "vector_add kernel launch") ||
        !check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize") ||
        !check_cuda(cudaMemcpy(result.data(), device_result, kBytes, cudaMemcpyDeviceToHost),
                    "cudaMemcpy device to host (result)")) {
        return false;
    }

    for (int i = 0; i < kSize; ++i) {
        const int expected = a[i] + b[i];
        if (result[i] != expected) {
            std::fprintf(stderr, "Mismatch at index %d: GPU=%d, CPU=%d\n",
                         i, result[i], expected);
            return false;
        }
    }
    std::printf("PASS: all %d GPU results match the CPU calculation.\n", kSize);
    return true;
}

}  // namespace

int main() {
    int runtime_version;
    if (!check_cuda(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion")) {
        return 1;
    }
    std::printf("CUDA runtime version: %d.%d (%d)\n",
                runtime_version / 1000, (runtime_version % 1000) / 10, runtime_version);
    std::fflush(stdout);

    int device;
    cudaDeviceProp properties{};
    if (!check_cuda(cudaGetDevice(&device), "cudaGetDevice") ||
        !check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties")) {
        return 1;
    }
    std::printf("CUDA device %d: %s\n", device, properties.name);
    std::printf("Compute capability: %d.%d\n", properties.major, properties.minor);
    std::fflush(stdout);

    int* device_buffer = nullptr;
    if (!check_cuda(cudaMalloc(&device_buffer, 3 * kBytes), "cudaMalloc")) {
        return 1;
    }
    const bool matched = run_vector_add(device_buffer);
    const bool freed = check_cuda(cudaFree(device_buffer), "cudaFree");
    return matched && freed ? 0 : 1;
}
