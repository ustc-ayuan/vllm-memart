#!/bin/bash

# 遇到错误立即停止脚本 (可选，但推荐)
set -e

echo "🧹 Cleaning up old builds..."
# 1. 串行执行删除，不加 &
# 2. 使用 -f 忽略不存在的文件
# 3. 删除 build 文件夹
rm -rf build/

# 4. 使用通配符 *.so 删除所有动态库，防止版本号变化导致删不掉
#    find . -maxdepth 1 -name "*.so" -delete 是更安全的方式，只删当前目录
rm -f _C*.so
# 或者如果你担心误删，可以用: rm -f _C*.so

echo "🚀 Starting build..."
# 5. 执行编译
python setup.py build_ext --inplace

echo "✅ Build finished!"