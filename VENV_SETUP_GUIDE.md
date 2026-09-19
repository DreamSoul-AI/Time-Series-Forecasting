# 虚拟环境安装和使用指南

## 🚀 快速开始

### 步骤1: 创建虚拟环境并安装依赖

```bash
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu
./setup_venv.sh
```

**安装过程**:
1. 创建Python虚拟环境（位置：`~/pytorch_venv`）
2. 选择PyTorch版本（CPU或GPU）
3. 安装所有必需的依赖包
4. 验证安装是否成功

**预计时间**: 5-10分钟（取决于网络速度）

---

### 步骤2: 启动训练

```bash
./start_training_venv.sh
```

这个脚本会：
- ✅ 自动激活虚拟环境
- ✅ 验证PyTorch安装
- ✅ 在screen中启动训练
- ✅ 保存训练日志

---

## 📋 详细说明

### 虚拟环境位置

```
~/pytorch_venv/
├── bin/
│   ├── python          # Python解释器
│   ├── pip             # pip包管理器
│   └── activate        # 激活脚本
├── lib/
│   └── python3.9/
│       └── site-packages/  # 安装的包
└── ...
```

---

## 🔧 手动操作

### 激活虚拟环境

```bash
source ~/pytorch_venv/bin/activate
```

激活后，命令提示符会显示 `(pytorch_venv)`

### 验证环境

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
```

### 运行训练（手动）

```bash
# 激活环境
source ~/pytorch_venv/bin/activate

# 进入项目目录
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu

# 运行训练
python src/train_model.py
```

### 退出虚拟环境

```bash
deactivate
```

---

## 📦 已安装的依赖

### 核心库
- **PyTorch** (2.0+) - 深度学习框架
- **torchvision** - 计算机视觉工具
- **torchaudio** - 音频处理工具

### 数据处理
- **numpy** - 数值计算
- **pandas** - 数据分析
- **scipy** - 科学计算

### 工具库
- **pyyaml** - YAML配置文件解析
- **tqdm** - 进度条显示
- **datasets** - HuggingFace数据集库
- **sentence-transformers** - 句子嵌入模型

### 可视化
- **matplotlib** - 绘图库
- **pillow** - 图像处理
- **torchinfo** - 模型信息显示

---

## 🎯 PyTorch版本选择

### CPU版本（推荐）
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**优点**:
- ✅ 兼容性好，适用于所有系统
- ✅ 安装包较小
- ✅ 不需要GPU驱动

**适用场景**: 开发、调试、小规模训练

### GPU版本 (CUDA 11.8)
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**优点**:
- ✅ 训练速度快
- ✅ 支持大规模模型

**要求**: 需要NVIDIA GPU和CUDA 11.8驱动

### GPU版本 (CUDA 12.1)
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**要求**: 需要NVIDIA GPU和CUDA 12.1驱动

---

## 🔍 常见问题

### Q1: 如何检查虚拟环境是否已激活？

```bash
which python
# 应该显示: /dkucc/home/sp656/pytorch_venv/bin/python
```

或查看命令提示符是否有 `(pytorch_venv)` 前缀

### Q2: 如何重新安装虚拟环境？

```bash
# 删除旧环境
rm -rf ~/pytorch_venv

# 重新运行安装脚本
./setup_venv.sh
```

### Q3: 如何添加新的依赖包？

```bash
# 激活环境
source ~/pytorch_venv/bin/activate

# 安装包
pip install package_name

# 更新requirements.txt
pip freeze > requirements.txt
```

### Q4: 虚拟环境占用多少空间？

通常占用 2-5 GB，取决于安装的PyTorch版本：
- CPU版本: ~2 GB
- GPU版本: ~4-5 GB

### Q5: 如何在不同项目间共享虚拟环境？

虚拟环境是独立的，建议每个项目使用独立环境。如需共享：
```bash
# 导出依赖
pip freeze > requirements.txt

# 在新项目中安装
pip install -r requirements.txt
```

---

## 📝 使用场景

### 场景1: 开发和调试

```bash
# 激活环境
source ~/pytorch_venv/bin/activate

# 运行测试
python src/test_model.py

# 退出
deactivate
```

### 场景2: 长时间训练（使用screen）

```bash
# 使用专用脚本（推荐）
./start_training_venv.sh

# 或手动
screen -S train
source ~/pytorch_venv/bin/activate
python src/train_model.py
# Ctrl+A, D 分离
```

### 场景3: 批量实验

```bash
source ~/pytorch_venv/bin/activate
python src/make.py --mode base --run train --num_experiments 4
```

---

## 🛠️ 维护和更新

### 更新pip

```bash
source ~/pytorch_venv/bin/activate
pip install --upgrade pip
```

### 更新PyTorch

```bash
source ~/pytorch_venv/bin/activate
pip install --upgrade torch torchvision torchaudio
```

### 更新所有包

```bash
source ~/pytorch_venv/bin/activate
pip list --outdated
pip install --upgrade package_name
```

### 清理缓存

```bash
pip cache purge
```

---

## 📊 性能对比

| 环境类型 | 安装时间 | 占用空间 | 隔离性 | 推荐度 |
|---------|---------|---------|--------|--------|
| 虚拟环境 | 5-10分钟 | 2-5 GB | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| Conda环境 | 10-20分钟 | 3-6 GB | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 系统全局 | 5分钟 | 2-5 GB | ⭐ | ⭐⭐ |

---

## 🎓 最佳实践

1. **始终使用虚拟环境**: 避免污染系统Python
2. **定期更新依赖**: 保持包的安全性和性能
3. **记录依赖版本**: 使用requirements.txt
4. **使用screen训练**: 避免SSH断开导致训练中断
5. **定期备份环境**: 导出requirements.txt

---

## 📚 相关文件

- **`setup_venv.sh`** - 虚拟环境安装脚本
- **`start_training_venv.sh`** - 使用虚拟环境的训练启动脚本
- **`activate_venv.sh`** - 快速激活虚拟环境
- **`requirements.txt`** - 依赖包列表
- **`SCREEN_TRAINING_GUIDE.md`** - Screen使用指南

---

## 🆘 获取帮助

如果遇到问题：

1. 检查虚拟环境是否激活
2. 验证PyTorch安装：`python -c "import torch"`
3. 查看错误日志：`tail -50 output/training_log_*.log`
4. 重新安装虚拟环境：`rm -rf ~/pytorch_venv && ./setup_venv.sh`

---

**创建时间**: 2025-11-27  
**适用于**: 10个LS设备训练配置
