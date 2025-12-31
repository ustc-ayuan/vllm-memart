// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// PyTorch bindings for memart custom operations
#include <torch/extension.h>
#include <torch/library.h>
#include "memart_ops.h"

TORCH_LIBRARY(memart_ops, m) {
    // Register the  dummy operation
    m.def(
        "memart_add_scale(Tensor! out, Tensor input, float scale) -> ()",
        [](torch::Tensor& out, const torch::Tensor& input, double scale) {
            
            memart_add_scale_cuda(out, input, static_cast<float>(scale));
        });
    // Register the AABB summary operation
    m.def(
        "compute_aabb(Tensor! out, Tensor input) -> ()",
        [](torch::Tensor& out, const torch::Tensor& input) {
            compute_aabb_cuda(out, input);
        }
    );
    // Register the MIP score operation
    m.def(
        "compute_mip(Tensor! out, Tensor query, Tensor key_summary) -> ()",
        [](torch::Tensor& out, const torch::Tensor& query, const torch::Tensor& key_summary) {
            compute_mip_cuda(out, query, key_summary);
        }
    );
    // Register the Reduce Max Blocks operation
    m.def(
        "reduce_max_blocks(Tensor! out, Tensor input) -> ()",
        [](torch::Tensor& out, const torch::Tensor& input) {
            reduce_max_blocks_cuda(out, input);
        }
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // 这里可以留空
    // 因为我们主要使用 torch.ops.* 来调用算子
    // 这个模块存在的唯一意义就是允许被 Python import，从而触发上面的 TORCH_LIBRARY 注册
}
