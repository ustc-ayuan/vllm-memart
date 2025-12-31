// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Dummy CUDA kernel for memart custom operations

#include <ATen/cuda/CUDAContext.h>
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h> 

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

template <typename scalar_t>
__global__ void aabb_summary_kernel(
  scalar_t* __restrict__ out,      
  const scalar_t* __restrict__ input, 
  const int block_size,
  const int num_heads,
  const int head_dim) {

  const int block_idx = blockIdx.x;   
  const int head_idx = blockIdx.y;    
  const int dim_idx = threadIdx.x;    

  if (dim_idx >= head_dim) return;

  int base_offset = block_idx * (block_size * num_heads * head_dim) + 
                    0 * (num_heads * head_dim) + 
                    head_idx * head_dim + 
                    dim_idx;
  
  float local_min = static_cast<float>(input[base_offset]);
  float local_max = local_min;

  const int stride = num_heads * head_dim;
  
  for (int t = 1; t < block_size; ++t) {
      base_offset += stride; 
      float val = static_cast<float>(input[base_offset]);
      
      local_min = fminf(local_min, val);
      local_max = fmaxf(local_max, val);
  }

  const int out_idx_min = block_idx * (2 * num_heads * head_dim) + 
                          0 * (num_heads * head_dim) + 
                          head_idx * head_dim + 
                          dim_idx;
                          
  const int out_idx_max = block_idx * (2 * num_heads * head_dim) + 
                          1 * (num_heads * head_dim) + 
                          head_idx * head_dim + 
                          dim_idx;

  out[out_idx_min] = static_cast<scalar_t>(local_min);
  out[out_idx_max] = static_cast<scalar_t>(local_max);
}

// =============================== MIP Score Kernel =============================== //

// Warp Reduce Sum
__device__ __forceinline__ float warpReduceSum(float val) {
    unsigned int mask = __activemask();
    for (int offset = 16; offset > 0; offset /= 2)
        val += __shfl_down_sync(mask, val, offset);
    return val;
}

// Block Reduce Sum (修复版)
__device__ __forceinline__ float blockReduceSum(float val) {
    val = warpReduceSum(val);

    if (blockDim.x <= 32) {
        return val;
    }

    static __shared__ float shared[32]; 
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    if (lane == 0) shared[wid] = val;
    
    __syncthreads();

    int num_warps = (blockDim.x + 31) / 32;

    val = (threadIdx.x < num_warps) ? shared[lane] : 0.0f;
    
    if (wid == 0) val = warpReduceSum(val);
    
    return val;
}

template <typename scalar_t>
__global__ void mip_score_kernel(
    scalar_t* __restrict__ out,         
    const scalar_t* __restrict__ query, 
    const scalar_t* __restrict__ key_summary, 
    const int num_blocks,
    const int query_len,
    const int q_num_heads,
    const int k_num_heads,
    const int head_dim,
    const int group_ratio 
) {
    const int block_idx = blockIdx.x; 
    const int token_idx = blockIdx.y; 
    const int q_head_idx = blockIdx.z; 
    const int dim_idx = threadIdx.x;   

    float product = 0.0f;

    if (dim_idx < head_dim) {
        const int k_head_idx = q_head_idx / group_ratio;

        long q_offset = (long)token_idx * (q_num_heads * head_dim) + 
                        (long)q_head_idx * head_dim + 
                        dim_idx;

        long k_min_offset = (long)block_idx * (2 * k_num_heads * head_dim) + 
                            0 * (k_num_heads * head_dim) + 
                            (long)k_head_idx * head_dim + 
                            dim_idx;
        
        long k_max_offset = k_min_offset + (k_num_heads * head_dim);

        float q_val = static_cast<float>(query[q_offset]);
        float k_min_val = static_cast<float>(key_summary[k_min_offset]);
        float k_max_val = static_cast<float>(key_summary[k_max_offset]);

        // MIP Logic
        product = (q_val > 0.0f) ? (q_val * k_max_val) : (q_val * k_min_val);
    }

    // Block Reduction
    product = blockReduceSum(product);

    if (threadIdx.x == 0) {
        long out_offset = (long)token_idx * (q_num_heads * num_blocks) + 
                          (long)q_head_idx * num_blocks + 
                          block_idx;
        // rsqrtf(x) 计算 1/sqrt(x)，速度比 1.0/sqrtf(x) 快
        float scale = rsqrtf(static_cast<float>(head_dim));
        
        // 在 float 精度下进行缩放，然后转回 scalar_t
        float scaled_res = static_cast<float>(product) * scale;
        
        out[out_offset] = static_cast<scalar_t>(scaled_res);
    }
}

// =============================== Reduce Max Kernel =============================== //

// Grid: (num_blocks + 255) / 256
// Block: 256
// 每个 Thread 处理一个 logical block (b)，遍历所有的 Q*H
template <typename scalar_t>
__global__ void reduce_max_blocks_kernel(
    float* __restrict__ out,          // [num_blocks] (Output scores, use float for precision)
    const scalar_t* __restrict__ input,  // [Q*H, num_blocks] (Softmaxed scores)
    const int batch_rows,             // Q * H
    const int num_blocks)             // B
{
    // 当前线程负责哪个 block
    const int b = blockIdx.x * blockDim.x + threadIdx.x;

    if (b >= num_blocks) return;

    // 初始化最小值
    float max_val = -1e30f; 

    // 循环遍历 Q*H 维度 (Strided Loop)
    // 内存访问模式: 
    // Iter 0: reads in[0 * B + b]
    // Iter 1: reads in[1 * B + b]
    // ...
    // 因为 adjacent threads 处理 adjacent b，所以内存读取是完全合并的(Coalesced)。
    for (int i = 0; i < batch_rows; ++i) {
        // 计算扁平化索引
        // Index = current_row * stride + current_col
        long idx = (long)i * num_blocks + b;
        
        float val = static_cast<float>(input[idx]);
        max_val = fmaxf(max_val, val);
    }

    out[b] = max_val;
}

}  // namespace memart

// =============================== Launchers ===============================  //

void memart_add_scale_cuda(
    torch::Tensor& out,
    const torch::Tensor& input,
    const float scale) {
  TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA");
  TORCH_CHECK(out.is_cuda(), "Output tensor must be on CUDA");
  
  const int64_t num_elements = input.numel();
  if (num_elements == 0) return;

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
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void compute_aabb_cuda(torch::Tensor& out, const torch::Tensor& input) {
  const int num_blocks = input.size(0);
  const int block_size = input.size(1);
  const int num_heads = input.size(2);
  const int head_dim = input.size(3);

  dim3 grid(num_blocks, num_heads);
  dim3 block(head_dim); 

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

void compute_mip_cuda(
    torch::Tensor& out, 
    const torch::Tensor& query, 
    const torch::Tensor& key_summary) 
{
    const int query_len = query.size(0);
    const int q_num_heads = query.size(2);
    const int head_dim = query.size(3);
    const int num_blocks = key_summary.size(0);
    const int k_num_heads = key_summary.size(2);

    TORCH_CHECK(q_num_heads % k_num_heads == 0, "Query heads must be multiple of Key heads (GQA)");
    const int group_ratio = q_num_heads / k_num_heads;

    dim3 grid(num_blocks, query_len, q_num_heads);
    int threads = head_dim;
    
    if (threads > 1024) threads = 1024; 

    dim3 block(threads);

    const auto stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(query.scalar_type(), "mip_score_kernel", ([&] {
        memart::mip_score_kernel<scalar_t><<<grid, block, 0, stream>>>(
            out.data_ptr<scalar_t>(),
            query.data_ptr<scalar_t>(),
            key_summary.data_ptr<scalar_t>(),
            num_blocks,
            query_len,
            q_num_heads,
            k_num_heads,
            head_dim,
            group_ratio
        );
    }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void reduce_max_blocks_cuda(
  torch::Tensor& out,
  const torch::Tensor& input) 
{
  // Input: [Q, H, B] -> Viewed as [Rows, Cols]
  // Rows = Q * H
  // Cols = B (num_blocks)
  
  // 确保输入是连续的，否则 stride 逻辑会错
  TORCH_CHECK(input.is_contiguous(), "Input tensor must be contiguous");
  
  const int num_blocks = input.size(-1); // Last dim
  const int total_elements = input.numel();
  const int batch_rows = total_elements / num_blocks;

  dim3 block(256);
  dim3 grid((num_blocks + 255) / 256);

  const auto stream = at::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND_HALF(input.scalar_type(), "reduce_max_blocks_kernel", ([&] {
      memart::reduce_max_blocks_kernel<scalar_t><<<grid, block, 0, stream>>>(
          out.data_ptr<float>(), // Output is always float
          input.data_ptr<scalar_t>(),
          batch_rows,
          num_blocks
      );
  }));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}