// Deterministic reduction of contiguous [outer, count, inner] FP32 partials.
// Each output belongs to one thread; no cross-block accumulation or atomics.
#include <cuda_runtime.h>
#include <cstdint>
#include <c10/cuda/CUDAException.h>

__global__ void fixed_order_sum_kernel(const float* source, float* output,
                                      int64_t outer, int64_t count, int64_t inner) {
    const int64_t output_index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (output_index >= outer * inner) return;
    const int64_t group = output_index / inner;
    const int64_t position = output_index % inner;
    const int64_t base = group * count * inner + position;
    float total = 0.f;
    for (int64_t index = 0; index < count; ++index) {
        total = total + source[base + index * inner];
    }
    output[output_index] = total;
}

void fixed_order_sum_cuda(const float* source, float* output,
                          int64_t outer, int64_t count, int64_t inner,
                          cudaStream_t stream) {
    constexpr int threads = 256;
    const int64_t elements = outer * inner;
    if (elements == 0) return;
    fixed_order_sum_kernel<<<(elements + threads - 1) / threads, threads, 0, stream>>>(
        source, output, outer, count, inner);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
