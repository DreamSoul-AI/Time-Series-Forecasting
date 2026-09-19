#!/bin/bash

# 正确设置Python路径的训练脚本

echo "=========================================="
echo "  启动训练（虚拟环境）"
echo "=========================================="
echo ""

# 激活虚拟环境
source ~/pytorch_venv/bin/activate

# 进入项目目录
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu

# 设置Python路径（添加src和ss/src目录）
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src:$(pwd)/ss/src"

echo "📁 当前目录: $(pwd)"
echo "🐍 Python路径: $PYTHONPATH"
echo "✅ 虚拟环境: $(which python)"
echo ""

# 验证导入
echo "🔍 验证模块导入..."
python -c "
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'ss/src')
import torch
from config import cfg
print('✅ PyTorch版本:', torch.__version__)
print('✅ config模块导入成功')
" 2>&1

if [ $? -ne 0 ]; then
    echo "❌ 模块导入失败"
    exit 1
fi

echo ""
echo "🚀 开始训练..."
echo ""

# 运行训练（设置Python路径）
PYTHONPATH="src:ss/src:$PYTHONPATH" python src/train_model.py 2>&1 | tee output/training_log_$(date +%Y%m%d_%H%M%S).log
