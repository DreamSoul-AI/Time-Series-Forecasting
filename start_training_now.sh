#!/bin/bash
# 快速启动训练脚本（使用虚拟环境）

echo "=================================="
echo "🚀 启动训练（10个LS设备 + 20000条序列）"
echo "=================================="
echo ""

# 激活虚拟环境
echo "📦 激活虚拟环境..."
source ~/pytorch_venv/bin/activate

# 验证PyTorch
echo "🔍 验证PyTorch..."
python -c "import torch; print(f'✅ PyTorch版本: {torch.__version__}')"
echo ""

# 进入项目目录
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu

# 创建日志文件名
LOG_FILE="output/training_log_$(date +%Y%m%d_%H%M%S).log"

echo "=================================="
echo "📝 训练配置"
echo "=================================="
echo "  设备数量: 10个LS光传感器"
echo "  序列数量: 20000条"
echo "  训练方式: mini-batch SGD"
echo "  日志文件: $LOG_FILE"
echo ""

echo "=================================="
echo "🎯 开始训练..."
echo "=================================="
echo ""

# 运行训练并保存日志
python src/train_model.py 2>&1 | tee "$LOG_FILE"

echo ""
echo "=================================="
echo "✅ 训练完成！"
echo "=================================="
echo "日志已保存到: $LOG_FILE"

