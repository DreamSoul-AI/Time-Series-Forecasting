#!/bin/bash
source ~/pytorch_venv/bin/activate
echo "✅ 虚拟环境已激活"
echo "当前Python: $(which python)"
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
