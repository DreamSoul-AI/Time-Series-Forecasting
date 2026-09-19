#!/bin/bash

# 使用虚拟环境的训练启动脚本

echo "=========================================="
echo "  10个LS设备 TimeMixer训练启动脚本"
echo "  (使用虚拟环境)"
echo "=========================================="
echo ""

# 虚拟环境路径
VENV_PATH="$HOME/pytorch_venv"
PROJECT_PATH="/dkucc/home/sp656/Smart-Home-Assistant-pushu"

# 检查虚拟环境是否存在
if [ ! -d "$VENV_PATH" ]; then
    echo "❌ 虚拟环境不存在: $VENV_PATH"
    echo ""
    echo "请先运行以下命令创建虚拟环境:"
    echo "  ./setup_venv.sh"
    echo ""
    exit 1
fi

# 检查是否已有训练会话在运行
if screen -list | grep -q "train"; then
    echo "⚠️  警告: 已有名为'train'的screen会话在运行"
    echo "请选择操作："
    echo "  1. 查看现有训练: screen -r train"
    echo "  2. 停止现有训练: screen -S train -X quit"
    echo "  3. 使用新名称: screen -S train2"
    exit 1
fi

# 进入项目目录
cd "$PROJECT_PATH"

echo "📁 当前目录: $(pwd)"
echo "📁 虚拟环境: $VENV_PATH"
echo ""

# 验证虚拟环境中的PyTorch
echo "🔍 验证虚拟环境..."
source "$VENV_PATH/bin/activate"
python -c "import torch; print(f'🐍 Python: {__import__(\"sys\").version.split()[0]}'); print(f'✅ PyTorch: {torch.__version__}'); print(f'🎮 CUDA: {torch.cuda.is_available()}')" 2>/dev/null

if [ $? -ne 0 ]; then
    echo "❌ 虚拟环境验证失败"
    echo "请重新运行: ./setup_venv.sh"
    exit 1
fi

deactivate
echo ""

# 显示训练配置
echo "📊 训练配置:"
echo "  - 设备数量: 10个LS光传感器"
echo "  - 设备列表: LS019, LS015, LS007, LS014, LS004, LS016, LS020, LS017, LS018, LS011"
echo "  - 预期样本数: 15,000-25,000"
echo "  - 模型: TimeMixer (Dual Tower)"
echo ""

# 询问是否继续
read -p "是否开始训练? (y/n): " -n 1 -r
echo ""

if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "❌ 训练已取消"
    exit 0
fi

echo ""
echo "🚀 启动训练..."
echo "提示: 训练将在screen会话'train'中运行"
echo "      使用 'screen -r train' 查看训练进度"
echo "      使用 Ctrl+A D 分离会话"
echo ""

# 创建screen会话并启动训练（使用虚拟环境）
screen -dmS train bash -c "
    # 激活虚拟环境
    source $VENV_PATH/bin/activate
    
    cd $PROJECT_PATH
    
    # 设置Python路径
    export PYTHONPATH=\"src:ss/src:\$PYTHONPATH\"
    
    echo '=========================================='
    echo '  训练开始时间: \$(date)'
    echo '=========================================='
    echo ''
    echo '虚拟环境: $VENV_PATH'
    echo 'Python路径: '\$PYTHONPATH
    python -c \"import torch; print(f'PyTorch版本: {torch.__version__}')\"
    echo ''
    
    # 运行训练
    python src/train_model.py 2>&1 | tee output/training_log_\$(date +%Y%m%d_%H%M%S).log
    
    echo ''
    echo '=========================================='
    echo '  训练结束时间: \$(date)'
    echo '=========================================='
    echo ''
    echo '按任意键关闭此窗口...'
    read
"

# 等待screen会话启动
sleep 2

# 检查是否成功启动
if screen -list | grep -q "train"; then
    echo "✅ 训练已成功启动！"
    echo ""
    echo "📝 常用命令:"
    echo "  查看训练进度:  screen -r train"
    echo "  分离会话:      Ctrl+A, 然后按 D"
    echo "  停止训练:      screen -S train -X quit"
    echo "  查看所有会话:  screen -ls"
    echo ""
    echo "📊 训练日志保存在: output/training_log_*.log"
    echo ""
    echo "💡 提示: 虚拟环境路径 $VENV_PATH"
else
    echo "❌ 启动失败，请检查错误信息"
    exit 1
fi
