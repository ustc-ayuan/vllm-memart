// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Dummy CUDA kernel for memart custom operations

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include "cuda_compat.h"
#include "memart_ops.h"

namespace memart {

// =============================== Dummy Kernel ===============================  //

template <typename scalar_t>
__global__ void memart_add_scale_kernel(
    scalar_t* __restrict__ out,
    const scalar_t* __restrict__ input,
    const scalar_t scale,
    const int64_t num_elements) {
  const int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < num_elements) {
    out[idx] = input[idx] * scale;
  }
}

// =============================== AABB Summary Kernel ===============================  //

// 辅助函数：原子更新 float 的 min/max (因为 CUDA 原生不支持 float 的 atomicMin/Max)
__device__ __forceinline__ float atomicMinFloat(float* addr, float value) {
  float old;
  old = (value >= 0) ? __int_as_float(atomicMin((int*)addr, __float_as_int(value))) :
                       __int_as_float(atomicMax((unsigned int*)addr, __float_as_uint(value)));
  return old;
}

__device__ __forceinline__ float atomicMaxFloat(float* addr, float value) {
  float old;
  old = (value >= 0) ? __int_as_float(atomicMax((int*)addr, __float_as_int(value))) :
                       __int_as_float(atomicMin((unsigned int*)addr, __float_as_uint(value)));
  return old;
}

// 核心 Kernel
// Grid: (num_blocks, num_heads)
// Block: (head_dim) -> 假设 head_dim <= 1024
template <typename scalar_t>
__global__ void aabb_summary_kernel(
  scalar_t* __restrict__ out,      // [num_blocks, 2, num_heads, head_dim]
  const scalar_t* __restrict__ input, // [num_blocks, block_size, num_heads, head_dim]
  const int block_size,
  const int num_heads,
  const int head_dim) {

  // 1. 确定当前处理的逻辑位置
  const int block_idx = blockIdx.x;   // 第几个 KV Block
  const int head_idx = blockIdx.y;    // 第几个 Attention Head
  const int dim_idx = threadIdx.x;    // Head Dim 的维度索引

  if (dim_idx >= head_dim) return;

  // 2. 初始化本地 Min/Max
  // 初始值取该维度在第一个 token 上的值
  int base_offset = block_idx * (block_size * num_heads * head_dim) + 
                    0 * (num_heads * head_dim) + 
                    head_idx * head_dim + 
                    dim_idx;
  
  scalar_t local_min = input[base_offset];
  scalar_t local_max = local_min;

  // 3. 遍历 Block 内的所有 Token (Loop over block_size)
  // stride 是 (num_heads * head_dim)
  const int stride = num_heads * head_dim;
  
  for (int t = 1; t < block_size; ++t) {
      // 更新 offset 到下一个 token
      base_offset += stride; 
      scalar_t val = input[base_offset];
      
      local_min = min(local_min, val);
      local_max = max(local_max, val);
  }

  // 4. 写入输出
  // Output layout: [num_blocks, 2, num_heads, head_dim]
  // Out stride for 2: num_heads * head_dim
  const int out_idx_min = block_idx * (2 * num_heads * head_dim) + 
                          0 * (num_heads * head_dim) + 
                          head_idx * head_dim + 
                          dim_idx;
                          
  const int out_idx_max = block_idx * (2 * num_heads * head_dim) + 
                          1 * (num_heads * head_dim) + 
                          head_idx * head_dim + 
                          dim_idx;

  out[out_idx_min] = local_min;
  out[out_idx_max] = local_max;
}


}  // namespace memart

// =============================== Dummy Launcher ===============================  //

void memart_add_scale_cuda(
    torch::Tensor& out,
    const torch::Tensor& input,
    const float scale) {
  TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA");
  TORCH_CHECK(out.is_cuda(), "Output tensor must be on CUDA");
  TORCH_CHECK(input.sizes() == out.sizes(), "Input and output sizes must match");

  const int64_t num_elements = input.numel();
  if (num_elements == 0) {
    return;
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(input));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  dim3 grid((num_elements + 255) / 256);
  dim3 block(256);

  AT_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "memart_add_scale_kernel", [&] {
        memart::memart_add_scale_kernel<scalar_t><<<grid, block, 0, stream>>>(
            out.data_ptr<scalar_t>(),
            input.data_ptr<scalar_t>(),
            static_cast<scalar_t>(scale),
            num_elements);
      });

  // Check for CUDA errors
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// =============================== AABB Summary Launcher ===============================  //

void compute_aabb_cuda(torch::Tensor& out, const torch::Tensor& input) {
  // Input shapes
  const int num_blocks = input.size(0);
  const int block_size = input.size(1);
  const int num_heads = input.size(2);
  const int head_dim = input.size(3);

  // Launch Config
  // 每个 CUDA Block 处理 (Block_ID, Head_ID)
  // 每个 Thread 处理一个 Head_Dim
  dim3 grid(num_blocks, num_heads);
  dim3 block(head_dim); 

  // Dynamic Shared Memory not used here, register is enough
  const auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(input.scalar_type(), "aabb_summary_kernel", ([&] {
      memart::aabb_summary_kernel<scalar_t><<<grid, block, 0, stream>>>(
          out.data_ptr<scalar_t>(),
          input.data_ptr<scalar_t>(),
          block_size,
          num_heads,
          head_dim
      );
  }));
  
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}


