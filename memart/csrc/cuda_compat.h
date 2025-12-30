// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Compatibility header for CUDA operations

#ifndef MEMART_CUDA_COMPAT_H
#define MEMART_CUDA_COMPAT_H

#include <cuda_runtime.h>

// Compatibility macros
#define VLLM_LDG(x) (*(x))

#endif  // MEMART_CUDA_COMPAT_H

