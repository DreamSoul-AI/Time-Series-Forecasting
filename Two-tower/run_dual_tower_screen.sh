#!/bin/bash
# =============================================================================
# Dual-Tower 模型训练脚本 (Screen 版本)
# =============================================================================
# 使用方法:
#   1. 直接运行: bash run_dual_tower_screen.sh
#   2. 后台运行: screen -S dual_tower bash run_dual_tower_screen.sh
#   3. 恢复会话: screen -r dual_tower
# =============================================================================

# 激活虚拟环境
source ~/pytorch_venv/bin/activate

# 设置工作目录
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu/Two-tower/src

# 输出文件路径
LOG_DIR="/dkucc/home/sp656/Smart-Home-Assistant-pushu/Two-tower/output/logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

# 创建日志目录
mkdir -p "${LOG_DIR}"

# 打印配置信息
echo "=============================================="
echo "Dual-Tower 模型训练 (Screen 版本)"
echo "=============================================="
echo "时间戳: ${TIMESTAMP}"
echo "日志文件: ${LOG_FILE}"
echo "Python: $(which python)"
echo "虚拟环境: ${VIRTUAL_ENV}"
echo "=============================================="

# 训练命令
python train.py 2>&1 | tee "${LOG_FILE}"

# 训练完成提示
echo ""
echo "=============================================="
echo "训练完成!"
echo "日志文件: ${LOG_FILE}"
echo "=============================================="

# 保持终端打开 (可选)
read -p "按 Enter 键退出..."
