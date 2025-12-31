# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Custom operations for memart."""

import torch
from typing import Optional

# Try to import the compiled memart ops
try:
    # 必须显式导入生成的扩展模块！
    # 这会触发底层 C++ 的 TORCH_LIBRARY 注册
    from . import _C 
    _memart_ops_available = True
except ImportError as e:
    # 打印警告，方便调试
    print(f"Warning: Could not load MemArt C++ extension: {e}")
    _memart_ops_available = False


def memart_add_scale(out: torch.Tensor, input: torch.Tensor, scale: float) -> None:
    """
    Dummy custom operation: scales input tensor and stores in output.
    
    Args:
        out: Output tensor (will be modified in-place)
        input: Input tensor
        scale: Scaling factor
    """
    if not _memart_ops_available:
        # Fallback to PyTorch operations if custom ops are not available
        out.copy_(input * scale)
        return
    
    # Call the registered operation via torch.ops
    try:
        torch.ops.memart_ops.memart_add_scale(out, input, scale)
    except AttributeError:
        # Fallback if ops not registered
        out.copy_(input * scale)


def compute_aabb(key_cache: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    计算 Key Cache Block 的 AABB 摘要 (Min/Max).
    
    Args:
        key_cache: [num_blocks, block_size, num_heads, head_dim]
        out: (Optional) [num_blocks, 2, num_heads, head_dim]
             如果为 None，会自动创建。
    
    Returns:
        out tensor
    """
    if not _memart_ops_available:
        raise RuntimeError("MemArt ops not compiled. Please run `python setup.py build_ext --inplace`.")

    # Shape 检查
    if key_cache.ndim != 4:
        raise ValueError(f"Expected 4D input, got {key_cache.shape}")
    
    num_blocks, block_size, num_heads, head_dim = key_cache.shape
    
    # 自动分配输出
    if out is None:
        out = torch.empty(
            (num_blocks, 2, num_heads, head_dim),
            dtype=key_cache.dtype,
            device=key_cache.device
        )
    else:
        # 简单检查输出 Shape
        expected_shape = (num_blocks, 2, num_heads, head_dim)
        if out.shape != expected_shape:
             raise ValueError(f"Output shape mismatch. Expected {expected_shape}, got {out.shape}")

    # 调用 C++ 算子
    torch.ops.memart_ops.compute_aabb(out, key_cache)
    
    return out

def compute_mip(query: torch.Tensor, key_summary: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    计算 Query 和 Key Block Summary 的最大内积 (Upper Bound Score)。
    支持 GQA (Group Query Attention).

    Args:
        query: [query_len, 1, q_num_heads, head_dim]
        key_summary: [num_blocks, 2, k_num_heads, head_dim] (AABB: index 0 is min, 1 is max)
        out: (Optional) [query_len, q_num_heads, num_blocks]

    Returns:
        out tensor
    """
    if not _memart_ops_available:
        raise RuntimeError("MemArt ops not compiled.")

    # Shape Unpacking
    q_len, _, q_heads, head_dim = query.shape
    n_blocks, _, k_heads, k_dim = key_summary.shape

    # Validation
    if head_dim != k_dim:
        raise ValueError(f"Head dim mismatch: Query {head_dim}, Key {k_dim}")
    if q_heads % k_heads != 0:
        raise ValueError(f"GQA mismatch: q_heads ({q_heads}) must be multiple of k_heads ({k_heads})")

    # Output Shape: [query_len, q_num_heads, num_blocks]
    # 我们按照 Attention 的习惯，把 batch/head 放在前面，blocks 放在最后
    target_shape = (q_len, q_heads, n_blocks)

    if out is None:
        out = torch.empty(target_shape, dtype=query.dtype, device=query.device)
    else:
        if out.shape != target_shape:
            raise ValueError(f"Output shape mismatch. Expected {target_shape}, got {out.shape}")

    torch.ops.memart_ops.compute_mip(out, query, key_summary)
    
    return out

def select_topk_blocks(scores: torch.Tensor, k: int) -> torch.Tensor:
    """
    根据 MIP Scores 选择 TopK 的 Block Indices.
    
    Logic:
      1. Softmax(scores, dim=-1)  -> Normalize over blocks
      2. Max(dim=0, dim=1)        -> Aggregate over Query & Heads
      3. TopK                     -> Select indices
      
    Args:
        scores: [query_len, q_num_heads, num_blocks] (Raw MIP scores)
        k: int
        
    Returns:
        indices: [k] (Int64 Tensor)
    """
    if not _memart_ops_available:
        # Fallback (纯 PyTorch 实现)
        assert False, "select_topk_blocks Not implemented, please run `python setup.py build_ext --inplace`."
        probs = torch.softmax(scores, dim=-1)
        flat_probs = probs.view(-1, scores.shape[-1]) # [Q*H, B]
        agg_scores = flat_probs.max(dim=0).values     # [B]
        return torch.topk(agg_scores, k=k).indices

    # 1. Softmax (使用 PyTorch 高度优化的实现)
    # 注意: dim=-1 是 num_blocks
    probs = torch.softmax(scores, dim=-1) 
    
    # 2. Custom Reduce Max
    # Input: [Q, H, B], Output: [B]
    num_blocks = scores.shape[-1]
    
    agg_scores = torch.empty((num_blocks,), dtype=torch.float32, device=scores.device)
    
    torch.ops.memart_ops.reduce_max_blocks(agg_scores, probs)
    
    # 3. TopK
    return torch.topk(agg_scores, k=k).indices

__all__ = ["memart_add_scale","compute_aabb","compute_mip", "select_topk_blocks"]

