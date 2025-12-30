
# MemArt Custom Operators Development Guide

本文档详细说明了如何在 `memart` 框架下添加新的 CUDA 算子、进行增量编译以及执行测试。我们使用 PyTorch C++ Extension 的 **In-tree Build** 模式。

## 📂 目录结构

开发算子主要涉及以下文件和目录：

```text
vllm-memart/
└── memart/
    ├── csrc/                  # [C++/CUDA 源码]
    │   ├── memart_kernels.cu  # CUDA Kernel 实现
    │   ├── torch_bindings.cpp # PyTorch C++ 绑定注册
    │   └── memart_ops.h       # 头文件声明
    ├── custom_ops.py          # [Python 封装] 对外暴露算子接口
    ├── setup.py               # [构建脚本]
    └── tests/                 # [测试目录] (建议新建)
        └── test_my_op.py

```

---

## 🛠️ Step 1: 编写 C++/CUDA 源码

### 1.1 在 `csrc/memart_kernels.cu` 中实现 Kernel

编写你的 CUDA kernel 和对应的 C++ 启动函数。

```cpp
#include <torch/all.h>
#include <cuda_runtime.h>

namespace memart {

// 1. CUDA Kernel 实现
template <typename scalar_t>
__global__ void my_new_op_kernel(scalar_t* out, const scalar_t* in, int size) {
    // ... kernel logic ...
}

} // namespace memart

// 2. C++ Launcher 函数 (供 PyTorch 绑定调用)
void my_new_op_cuda(torch::Tensor& out, const torch::Tensor& in) {
    // 检查输入
    TORCH_CHECK(in.is_cuda(), "Input must be a CUDA tensor");
    
    // Launch Kernel (省略具体 dispatch 逻辑，参考现有代码)
    // ...
}

```

### 1.2 在 `csrc/torch_bindings.cpp` 中注册接口


```cpp
#include <torch/library.h>

// 声明外部函数
void my_new_op_cuda(torch::Tensor& out, const torch::Tensor& in);

TORCH_LIBRARY(memart_ops, m) {
    // 注册算子
    m.def(
        // Schema: 定义 Python 端的调用签名
        "my_new_op(Tensor! out, Tensor in) -> ()", 
        
        // Lambda 绑定
        [](torch::Tensor& out, const torch::Tensor& in) {
            my_new_op_cuda(out, in);
        }
    );
}

```

---

## 🏗️ Step 2: 增量编译 (Build)

我们使用 `setup.py build_ext --inplace` 命令在当前目录下生成 `.so` 文件。

**必须在 `memart/` 子目录下执行命令！**

```bash
# 1. 进入 memart 目录
cd vllm-memart/memart

# 2. 执行编译
# --inplace: 将编译好的 .so 文件直接放在当前目录，而不是 build/ 临时目录
python setup.py build_ext --inplace

```

**编译成功标志**：
在 `memart/` 目录下会出现一个名为 `_C.cpython-xxx-linux-gnu.so` 的文件。

> **提示**：如果修改了 C++ 代码，只需重新运行上述命令即可，系统会自动检测变动并增量编译。

---

## 🐍 Step 3: Python 注册与封装

在 `memart/custom_ops.py` 中封装底层的 C++ 算子，提供类型检查和文档。

```python
import torch

# 1. 显式导入 _C 扩展库以触发注册
try:
    from . import _C
    _ops_available = True
except ImportError:
    print("Warning: MemArt C++ extension not compiled.")
    _ops_available = False

# 2. 定义 Python 接口
def my_new_op(input_tensor: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    """
    My new custom operator description.
    """
    if out is None:
        out = torch.empty_like(input_tensor)

    if _ops_available:
        # 调用格式: torch.ops.库名.函数名
        # 库名对应 TORCH_LIBRARY(memart_ops, m) 中的 memart_ops
        torch.ops.memart_ops.my_new_op(out, input_tensor)
    else:
        # (可选) Python Fallback 实现
        pass
        
    return out

```

---

## 🧪 Step 4: 编写与执行测试

建议在项目根目录下运行测试，以确保 Python 包路径解析正确。

### 4.1 编写测试脚本 (`tests/test_new_op.py`)

```python
import torch
import pytest
# 从 memart.custom_ops 导入
from memart.custom_ops import my_new_op

def test_my_op_correctness():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    device = "cuda"
    x = torch.randn(10, device=device)
    
    # 运行算子
    y = my_new_op(x)
    
    # 验证结果 (假设是 identity)
    assert torch.allclose(y, x), "Output mismatches input!"
    print("✅ Test Passed!")

if __name__ == "__main__":
    test_my_op_correctness()

```

### 4.2 执行测试

**方法 A：作为模块运行 (推荐)**
回到项目根目录 (`vllm-memart/`) 执行：

```bash
cd .. # 回到 vllm-memart 根目录
python -m memart.tests.test_new_op

```

**方法 B：设置 PYTHONPATH 运行**

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
python memart/tests/test_new_op.py

```

---

