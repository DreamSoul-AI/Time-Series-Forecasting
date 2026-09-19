#!/bin/bash

echo "=========================================="
echo "  创建虚拟环境并安装依赖"
echo "=========================================="
echo ""

# 设置虚拟环境路径
VENV_PATH="$HOME/pytorch_venv"
PROJECT_PATH="/dkucc/home/sp656/Smart-Home-Assistant-pushu"

echo "📁 虚拟环境路径: $VENV_PATH"
echo "📁 项目路径: $PROJECT_PATH"
echo ""

# 检查是否已存在虚拟环境
if [ -d "$VENV_PATH" ]; then
    echo "⚠️  虚拟环境已存在: $VENV_PATH"
    read -p "是否删除并重新创建? (y/n): " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "🗑️  删除旧环境..."
        rm -rf "$VENV_PATH"
    else
        echo "❌ 取消操作"
        exit 0
    fi
fi

# 创建虚拟环境
echo "🔧 创建虚拟环境..."
python3 -m venv "$VENV_PATH"

if [ $? -ne 0 ]; then
    echo "❌ 创建虚拟环境失败"
    echo "请确保已安装 python3-venv:"
    echo "  sudo yum install python3-devel"
    exit 1
fi

echo "✅ 虚拟环境创建成功"
echo ""

# 激活虚拟环境
echo "🔄 激活虚拟环境..."
source "$VENV_PATH/bin/activate"

# 升级pip
echo "⬆️  升级pip..."
pip install --upgrade pip

echo ""
echo "=========================================="
echo "  安装PyTorch和依赖"
echo "=========================================="
echo ""

# 询问安装CPU还是GPU版本
echo "请选择PyTorch版本:"
echo "  1. CPU版本 (推荐，兼容性好)"
echo "  2. GPU版本 (CUDA 11.8)"
echo "  3. GPU版本 (CUDA 12.1)"
read -p "请输入选项 (1/2/3): " -n 1 -r
echo ""

case $REPLY in
    1)
        echo "📦 安装CPU版本PyTorch..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        ;;
    2)
        echo "📦 安装GPU版本PyTorch (CUDA 11.8)..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        ;;
    3)
        echo "📦 安装GPU版本PyTorch (CUDA 12.1)..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
        ;;
    *)
        echo "❌ 无效选项，默认安装CPU版本"
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
        ;;
esac

echo ""
echo "📦 安装其他依赖..."

# 安装核心依赖
pip install numpy pandas scipy
pip install pyyaml
pip install tqdm
pip install datasets
pip install sentence-transformers
pip install torchinfo
pip install matplotlib
pip install pillow

echo ""
echo "=========================================="
echo "  验证安装"
echo "=========================================="
echo ""

# 验证PyTorch
echo "🔍 验证PyTorch安装..."
python -c "
import torch
import numpy as np
import pandas as pd
import yaml

print('✅ PyTorch版本:', torch.__version__)
print('✅ CUDA可用:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('✅ CUDA版本:', torch.version.cuda)
    print('✅ GPU数量:', torch.cuda.device_count())
print('✅ NumPy版本:', np.__version__)
print('✅ Pandas版本:', pd.__version__)
"

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "  ✅ 安装成功！"
    echo "=========================================="
    echo ""
    echo "📝 使用说明:"
    echo ""
    echo "1. 激活虚拟环境:"
    echo "   source $VENV_PATH/bin/activate"
    echo ""
    echo "2. 运行训练:"
    echo "   cd $PROJECT_PATH"
    echo "   python src/train_model.py"
    echo ""
    echo "3. 退出虚拟环境:"
    echo "   deactivate"
    echo ""
    echo "4. 使用screen训练（推荐）:"
    echo "   ./start_training_venv.sh"
    echo ""
else
    echo ""
    echo "❌ 安装验证失败，请检查错误信息"
    exit 1
fi

# 创建激活脚本
echo "📝 创建快速激活脚本..."
cat > "$PROJECT_PATH/activate_venv.sh" << 'EOF'
#!/bin/bash
source ~/pytorch_venv/bin/activate
echo "✅ 虚拟环境已激活"
echo "当前Python: $(which python)"
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
EOF
chmod +x "$PROJECT_PATH/activate_venv.sh"

echo "✅ 已创建 activate_venv.sh"
echo ""
echo "🎉 全部完成！虚拟环境已准备就绪"
