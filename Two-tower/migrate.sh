#!/bin/bash
# ==============================================================================
# Dual-Tower 模型迁移脚本
# 使用方法: 在新服务器上运行 ./migrate.sh
# ==============================================================================

set -e  # 遇到错误立即退出

echo "=========================================="
echo "Dual-Tower 模型迁移脚本"
echo "=========================================="

# 1. 检查Python版本
echo "[1/6] 检查Python版本..."
python3 --version
if [ $(python3 -c "import sys; print(sys.version_info.major)") -lt 3 ]; then
    echo "❌ 需要 Python 3.8+"
    exit 1
fi
echo "✅ Python 版本检查通过"

# 2. 安装 PyTorch (GPU版本)
echo "[2/6] 安装 PyTorch..."
echo "请选择你的CUDA版本:"
echo "  1) CUDA 12.1 (RTX 40系列, A100, H100)"
echo "  2) CUDA 11.8 (RTX 30系列, V100, A40)"
echo "  3) CPU版本 (无GPU)"
read -p "请选择 [1/2/3]: " choice

case $choice in
    1)
        echo "安装 CUDA 12.1 版本..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
        ;;
    2)
        echo "安装 CUDA 11.8 版本..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        ;;
    3)
        echo "安装 CPU 版本..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        ;;
    *)
        echo "❌ 无效选择，安装CPU版本..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        ;;
esac

# 3. 验证 PyTorch 安装
echo "[3/6] 验证 PyTorch 安装..."
python3 -c "
import torch
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU型号: {torch.cuda.get_device_name(0)}')
    print(f'GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
"

# 4. 安装其他依赖
echo "[4/6] 安装其他依赖..."
pip install numpy pandas scipy pyyaml tqdm
pip install matplotlib pillow tensorboard

# 5. 验证安装
echo "[5/6] 验证完整安装..."
python3 -c "
import torch
import numpy
import pandas
import yaml
import matplotlib
print('✅ 所有核心依赖安装成功')
"

# 6. 创建输出目录
echo "[6/6] 创建输出目录..."
mkdir -p Two-tower/src/Two-tower/dotproduct/checkpoints
mkdir -p Two-tower/output/logs
mkdir -p Two-tower/output/exp

echo ""
echo "=========================================="
echo "✅ 迁移准备完成！"
echo "=========================================="
echo ""
echo "下一步操作:"
echo "  1. 传输数据文件: Two-tower/data/"
echo "  2. 传输模型文件: Two-tower/src/Two-tower/dotproduct/checkpoints/"
echo "  3. 修改配置: Two-tower/config_dual_tower.yml 中的 data_dir 路径"
echo "  4. 开始训练: cd Two-tower/src && python train.py"
echo ""
echo "推荐的GPU批量大小:"
echo "  - RTX 3060 12GB: batch_size=32"
echo "  - RTX 4060 8GB:  batch_size=16"
echo "  - RTX 4090 24GB: batch_size=64"
echo ""
