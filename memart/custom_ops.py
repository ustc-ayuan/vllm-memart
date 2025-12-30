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

__all__ = ["memart_add_scale","compute_aabb"]

