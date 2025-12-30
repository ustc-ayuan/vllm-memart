# SPDX-License-Identifier: Apache-2.0
"""Setup script for memart module (In-tree build)."""

import os
from pathlib import Path
from setuptools import setup

# === 修改点 1: 不再获取 parent.parent，只关注当前目录 ===
CURRENT_DIR = Path(__file__).parent

def get_sources():
    csrc_dir = Path("csrc") # 相对路径
    sources = []
    
    kernel_file = csrc_dir / "memart_kernels.cu"
    if kernel_file.exists():
        sources.append(str(kernel_file))
    
    bindings_file = csrc_dir / "torch_bindings.cpp"
    if bindings_file.exists():
        sources.append(str(bindings_file))
    
    return sources

def get_include_dirs():
    return ["csrc"] # 只包含当前的 csrc

def get_ext_modules():
    try:
        import torch
        from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension
    except ImportError:
        return []

    ext_modules = []
    if torch.cuda.is_available() and CUDA_HOME is not None:
        sources = get_sources()
        if sources:
            ext_modules.append(
                CUDAExtension(
                    # === 修改点 2: 名字保持为 _C ===
                    # 配合下面的 setup 配置，这会直接在当前目录生成 _C.so
                    name="_C", 
                    sources=sources,
                    include_dirs=get_include_dirs(),
                    extra_compile_args={
                        "cxx": ["-O3", "-std=c++17"],
                        "nvcc": [
                            "-O3", "--use_fast_math",
                            "-U__CUDA_NO_HALF_OPERATORS__",
                            "-U__CUDA_NO_HALF_CONVERSIONS__",
                            "-U__CUDA_NO_HALF2_OPERATORS__",
                            "--expt-relaxed-constexpr", "--expt-extended-lambda",
                        ],
                    },
                )
            )
    return ext_modules

def get_cmdclass():
    try:
        from torch.utils.cpp_extension import BuildExtension
        return {"build_ext": BuildExtension}
    except ImportError:
        return {}

setup(
    name="memart_ops_internal", # 名字随便起，反正不发包
    version="0.1.0",
    ext_modules=get_ext_modules(),
    cmdclass=get_cmdclass(),
    # === 关键修复：显式设置为空列表 ===
    # 这告诉 setuptools："别费劲去扫描目录了，我不打包任何 Python 源码，
    # 我只关心 ext_modules 里的编译任务。"
    packages=[],
)