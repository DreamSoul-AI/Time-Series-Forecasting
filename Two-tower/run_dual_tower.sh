#!/bin/bash
# Dual-Tower 模型训练启动脚本

# 激活虚拟环境
source ~/pytorch_venv/bin/activate

# 进入项目目录
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu/Two-tower/src

# 运行训练
python train.py

# 保持终端打开（可选）
read -p "按 Enter 键退出..."
