# Screen训练使用指南

## 🚀 快速开始

### 方法1：使用启动脚本（推荐）

```bash
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu
./start_training.sh
```

脚本会自动：
- ✅ 检查是否有正在运行的训练
- ✅ 显示训练配置信息
- ✅ 在screen中启动训练
- ✅ 保存训练日志到文件

---

### 方法2：手动启动

```bash
# 1. 创建screen会话
screen -S train

# 2. 进入项目目录
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu

# 3. 启动训练
python src/train_model.py

# 4. 分离会话（按键）
# Ctrl+A, 然后按 D
```

---

## 📝 Screen常用命令

### 基本操作

```bash
# 创建新会话
screen -S train              # 创建名为"train"的会话

# 查看所有会话
screen -ls                   # 列出所有screen会话

# 重新连接会话
screen -r train              # 连接到"train"会话

# 分离会话（在screen内部）
Ctrl+A, D                    # 按Ctrl+A，松开，再按D

# 强制分离并连接
screen -d -r train           # 如果会话被占用，强制分离后连接

# 终止会话
screen -S train -X quit      # 从外部终止"train"会话
# 或在会话内部输入: exit
```

### 高级操作

```bash
# 创建会话并直接运行命令
screen -dmS train python src/train_model.py

# 向会话发送命令
screen -S train -X stuff "python src/train_model.py\n"

# 查看会话但不连接（只读模式）
screen -x train

# 滚动查看历史输出（在screen内部）
Ctrl+A, [                    # 进入复制模式，可以用方向键滚动
ESC                          # 退出复制模式
```

---

## 🔍 监控训练进度

### 方法1：连接到screen会话

```bash
screen -r train
```

在会话中可以实时查看训练输出。

### 方法2：查看日志文件

```bash
# 实时查看最新日志
tail -f output/training_log_*.log

# 查看最后100行
tail -n 100 output/training_log_*.log

# 搜索特定内容
grep "Loss" output/training_log_*.log
grep "Epoch" output/training_log_*.log
```

### 方法3：使用watch命令

```bash
# 每2秒刷新一次日志末尾
watch -n 2 "tail -n 30 output/training_log_*.log"

# 监控GPU使用情况
watch -n 1 nvidia-smi
```

---

## 📊 训练状态检查

### 检查训练是否在运行

```bash
# 方法1：检查screen会话
screen -ls | grep train

# 方法2：检查Python进程
ps aux | grep train_model.py

# 方法3：检查GPU使用
nvidia-smi  # 如果使用GPU
```

### 查看训练输出

```bash
# 连接到训练会话
screen -r train

# 预期看到的输出：
# 🔧 使用10个LS光传感器设备进行训练
# 📊 训练集数量限制: 无限制
# 训练集大小: XXXXX 个样本
# 📦 检测到 10 个设备
# [Epoch 1, Batch 0] Loss: X.XXXX
```

---

## ⚠️ 常见问题

### 问题1：screen命令不存在

```bash
# 安装screen
sudo apt-get install screen  # Ubuntu/Debian
sudo yum install screen       # CentOS/RHEL
```

### 问题2：无法连接到会话

```bash
# 检查会话是否存在
screen -ls

# 如果显示"Attached"，强制分离后连接
screen -d -r train
```

### 问题3：训练意外停止

```bash
# 检查日志文件
tail -n 100 output/training_log_*.log

# 检查系统日志
dmesg | tail -n 50

# 检查是否内存不足
free -h
```

### 问题4：想要停止训练

```bash
# 方法1：连接到会话后按Ctrl+C
screen -r train
# 然后按 Ctrl+C

# 方法2：直接终止会话
screen -S train -X quit

# 方法3：杀死Python进程
pkill -f train_model.py
```

---

## 🎯 最佳实践

### 1. 启动前检查

```bash
# 检查GPU状态
nvidia-smi

# 检查磁盘空间
df -h

# 检查内存
free -h

# 确认配置
cat src/train_model.py | grep "merged_subset"
```

### 2. 训练期间

```bash
# 定期检查进度（每小时）
screen -r train  # 快速查看
Ctrl+A, D        # 分离

# 监控资源使用
watch -n 5 nvidia-smi  # GPU
htop                   # CPU和内存
```

### 3. 训练完成后

```bash
# 查看完整日志
less output/training_log_*.log

# 检查模型输出
ls -lh output/exp/

# 关闭screen会话
screen -S train -X quit
```

---

## 📋 快速参考卡

| 操作 | 命令 |
|------|------|
| 启动训练 | `./start_training.sh` |
| 查看训练 | `screen -r train` |
| 分离会话 | `Ctrl+A, D` |
| 停止训练 | `screen -S train -X quit` |
| 查看日志 | `tail -f output/training_log_*.log` |
| 查看GPU | `nvidia-smi` |
| 列出会话 | `screen -ls` |

---

## 🔧 训练配置信息

- **设备数量**: 10个LS光传感器
- **设备列表**: LS019, LS015, LS007, LS014, LS004, LS016, LS020, LS017, LS018, LS011
- **预期样本数**: 15,000-25,000
- **预期训练时间**: 数小时到数天（取决于硬件和epoch数）
- **输出目录**: `output/exp/`
- **日志目录**: `output/training_log_*.log`

---

## 💡 提示

1. **长时间训练**：建议使用screen或tmux，避免SSH断开导致训练中断
2. **日志保存**：脚本会自动保存日志到文件，方便后续分析
3. **资源监控**：定期检查GPU/CPU使用情况，确保训练正常
4. **备份模型**：训练完成后及时备份模型文件
5. **多次实验**：可以创建多个screen会话运行不同配置

---

**创建时间**: 2025-11-27  
**适用于**: 10个LS设备训练配置
