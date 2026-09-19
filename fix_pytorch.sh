#!/bin/bash

echo "=========================================="
echo "  PyTorch环境修复脚本"
echo "=========================================="
echo ""

# 检查当前Python环境
echo "📍 当前Python环境:"
which python
python --version
echo ""

# 方案1: 重新安装PyTorch
echo "🔧 方案1: 重新安装PyTorch"
echo "----------------------------------------"
echo "这将卸载并重新安装PyTorch及相关库"
echo ""
read -p "是否执行方案1? (y/n): " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "正在卸载旧的PyTorch..."
    pip uninstall -y torch torchvision torchaudio 2>/dev/null
    
    echo ""
    echo "正在安装PyTorch (CPU版本)..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    
    echo ""
    echo "验证安装..."
    python -c "import torch; print(f'✅ PyTorch {torch.__version__} 安装成功')" && exit 0
fi

echo ""
echo "=========================================="
echo "  其他解决方案"
echo "=========================================="
echo ""
echo "方案2: 使用Conda环境 (推荐)"
echo "----------------------------------------"
echo "如果系统有conda，建议创建独立环境:"
echo ""
echo "  conda create -n pytorch_env python=3.9"
echo "  conda activate pytorch_env"
echo "  conda install pytorch torchvision torchaudio cpuonly -c pytorch"
echo ""
echo "方案3: 使用系统PyTorch"
echo "----------------------------------------"
echo "如果系统已安装PyTorch模块:"
echo ""
echo "  module load pytorch"
echo "  或"
echo "  module load python/pytorch"
echo ""
echo "方案4: 检查模块系统"
echo "----------------------------------------"
echo "在HPC系统上，通常需要加载模块:"
echo ""
echo "  module avail pytorch"
echo "  module load pytorch/版本号"
echo ""
