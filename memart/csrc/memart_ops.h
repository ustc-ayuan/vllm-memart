// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Header file for memart custom operations

#pragma once

#include <torch/extension.h>

// Forward declaration of CUDA kernel wrapper
void memart_add_scale_cuda(
    torch::Tensor& out,
    const torch::Tensor& input,
    const float scale);
    
void compute_aabb_cuda(
    torch::Tensor& out, 
    const torch::Tensor& input);

void compute_mip_cuda(
    torch::Tensor& out, 
    const torch::Tensor& query, 
    const torch::Tensor& key_summary);

void reduce_max_blocks_cuda(
        torch::Tensor& out,
        const torch::Tensor& input);