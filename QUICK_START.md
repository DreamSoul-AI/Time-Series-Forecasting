# 🚀 快速开始指南

## 一键安装和启动训练

### 步骤1: 创建虚拟环境（首次运行）

```bash
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu
./setup_venv.sh
```

**选择PyTorch版本**:
- 选项1: CPU版本（推荐，兼容性好）
- 选项2: GPU版本 CUDA 11.8
- 选项3: GPU版本 CUDA 12.1

**预计时间**: 5-10分钟

---

### 步骤2: 启动训练

```bash
./start_training_venv.sh
```

**自动完成**:
- ✅ 激活虚拟环境
- ✅ 验证PyTorch
- ✅ 在screen中启动训练
- ✅ 保存日志到文件

---

### 步骤3: 查看训练进度

```bash
# 连接到训练会话
screen -r train

# 分离会话（不停止训练）
# 按 Ctrl+A, 然后按 D

# 查看日志文件
tail -f output/training_log_*.log
```

---

## 📊 训练配置

- **设备数量**: 10个LS光传感器
- **设备列表**: LS019, LS015, LS007, LS014, LS004, LS016, LS020, LS017, LS018, LS011
- **预期样本数**: 15,000-25,000
- **模型**: TimeMixer (Dual Tower)
- **原始记录数**: ~258,518条

---

## 🔍 常用命令

| 操作 | 命令 |
|------|------|
| 创建虚拟环境 | `./setup_venv.sh` |
| 启动训练 | `./start_training_venv.sh` |
| 查看训练 | `screen -r train` |
| 分离会话 | `Ctrl+A, D` |
| 停止训练 | `screen -S train -X quit` |
| 查看日志 | `tail -f output/training_log_*.log` |
| 激活环境 | `source ~/pytorch_venv/bin/activate` |

---

## 📁 项目文件

### 安装脚本
- `setup_venv.sh` - 创建虚拟环境并安装依赖
- `requirements.txt` - Python依赖列表

### 训练脚本
- `start_training_venv.sh` - 使用虚拟环境启动训练
- `src/train_model.py` - 训练主程序

### 配置文件
- `src/dataset/dataset.py` - 数据集配置（10个LS设备）
- `src/model/timemixer.py` - TimeMixer模型

### 文档
- `VENV_SETUP_GUIDE.md` - 虚拟环境详细指南
- `SCREEN_TRAINING_GUIDE.md` - Screen使用指南
- `10_LS_DEVICES_CONFIG.md` - 10设备配置说明
- `TRAINING_SCALE_UP.md` - 训练扩展文档

---

## ⚠️ 注意事项

1. **首次运行**: 必须先执行 `./setup_venv.sh` 创建虚拟环境
2. **网络连接**: 安装依赖需要网络连接
3. **磁盘空间**: 虚拟环境约占用2-5GB空间
4. **训练时间**: 根据硬件和数据量，可能需要数小时到数天

---

## 🎯 预期输出

训练启动后会看到：

```
🔧 使用10个LS光传感器设备进行训练
📊 训练集数量限制: 无限制（使用全部数据）
训练集大小: 18245 个样本

📦 检测到 10 个设备:
  设备ID 1: 3200 个样本  (LS019)
  设备ID 2: 1800 个样本  (LS015)
  ...
✅ 构建了 570 个多设备均衡batch

开始模型训练...
[Epoch 1, Batch 0] Loss: 0.1234
```

---

## 🆘 遇到问题？

### PyTorch导入错误
```bash
# 重新安装虚拟环境
rm -rf ~/pytorch_venv
./setup_venv.sh
```

### 训练无法启动
```bash
# 检查虚拟环境
source ~/pytorch_venv/bin/activate
python -c "import torch; print(torch.__version__)"
```

### 查看详细错误
```bash
# 查看最新日志
tail -100 output/training_log_*.log
```

---

## 📚 更多信息

- 虚拟环境详细说明: `VENV_SETUP_GUIDE.md`
- Screen使用教程: `SCREEN_TRAINING_GUIDE.md`
- 10设备配置: `10_LS_DEVICES_CONFIG.md`

---

**准备好了吗？开始训练吧！**

```bash
./setup_venv.sh && ./start_training_venv.sh
```
