# Dual-Tower 模型项目总结与迁移指南

## 📋 一、项目概述

### 1.1 研究目标
**智能家居传感器时间序列预测**：基于历史72小时数据，预测未来24小时的传感器值。

### 1.2 数据集信息
| 项目 | 值 |
|-----|-----|
| 数据集 | CASAS Smart Home (HH105-2015-10LS) |
| 采样频率 | 5分钟/步 |
| 传感器数量 | 16个 |
| 训练样本 | 204,572 |
| 验证样本 | 22,963 |
| 测试样本 | 24,046 |

### 1.3 时间划分问题 ⚠️
```
训练集: 2015年1月
验证集: 2015年9月
测试集: 2015年9月（不同时期）
```

**这是导致严重过拟合的根本原因！**

---

## 🏗️ 二、模型架构

### 2.1 整体框架
```
┌─────────────────────────────────────────────────────────────────┐
│                      Dual-Tower Model                            │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────┐    ┌─────────────────────┐             │
│  │   Context Tower    │    │    Query Tower      │             │
│  │   (历史编码器)      │    │   (时空定位器)      │             │
│  └──────────┬──────────┘    └──────────┬──────────┘             │
│             │                          │                         │
│             ▼                          ▼                         │
│  ┌─────────────────────┐    ┌─────────────────────┐             │
│  │  TimeMixer PDM     │    │  RFF + MLP         │             │
│  │  - Series Decomp   │    │  - 时间周期性编码   │             │
│  │  - Past Decomposing│    │  - 设备嵌入        │             │
│  │    Mixing          │    │  - 相对/绝对时间    │             │
│  │  - 2 PDM Blocks   │    │                    │             │
│  │  - Down Sampling   │    │                    │             │
│  └──────────┬──────────┘    └──────────┬──────────┘             │
│             │                          │                         │
│             ▼                          ▼                         │
│         [B, 864, D]              [B, 288, D]                    │
│             │                          │                         │
│             └──────────┬───────────────┘                         │
│                        ▼                                         │
│            ┌─────────────────────┐                               │
│            │  Interaction Layer  │                               │
│            │  (Dot Product)      │                               │
│            └──────────┬──────────┘                               │
│                       ▼                                          │
│            ┌─────────────────────┐                               │
│            │   Prediction Head   │                               │
│            │   (Regression MLP)  │                               │
│            └──────────┬──────────┘                               │
│                       ▼                                          │
│                   [B, 288, 1]                                    │
│                   预测值输出                                      │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 模型参数
```python
# config_dual_tower.yml
d_model: 64                    # 嵌入维度
num_sensors: 16                # 传感器数量
context_layers: 2              # PDM层数
context_max_len: 864           # 3天历史 (864步)
pred_len: 288                  # 24小时预测 (288步)
rff_dim: 16                    # RFF输出维度
total_params: 85,633           # 总参数量
interaction_type: dot_product  # 交互方式
```

### 2.3 核心组件说明

| 组件 | 作用 | 输入/输出 |
|-----|-----|---------|
| **TimeMixer PDM** | 时间序列分解+多尺度混合 | [B, 864, D] → [B, D] |
| **RFF** | 捕捉时间周期性，支持外推 | [B, 288] → [B, 16] |
| **Device Embedding** | 共享设备嵌入 | [B] → [B, D] |
| **Dot Product Interaction** | Context与Query交互 | [B,D] + [B,288,D] → [B,288,2D] |
| **Prediction Head** | 最终回归预测 | [B,288,2D] → [B,288,1] |

---

## ⚠️ 三、问题总结

### 3.1 严重过拟合
```
最佳模型: Epoch 1 (Val Loss: 3.8232)
最终模型: Epoch 50 (Val Loss: 4.9371) ❌
过拟合差距: 2.48 (Train vs Val)
```

### 3.2 根本原因
1. **时间分布漂移**: 训练(1月) vs 验证(9月) 差异巨大
2. **RFF过拟合**: 学到了训练集的时间特定模式
3. **正则化不足**: 无Dropout, weight_decay=0

### 3.3 建议修复方案
```yaml
# 1. 数据划分 (推荐)
# 按时间顺序划分，使用相邻时间段
train: 2015-01 ~ 2015-08
val:   2015-09 (前7天)
test:  2015-09 (后7天)

# 2. 添加正则化
optimizer:
  lr: 0.001
  weight_decay: 0.01      # 添加L2正则化

model:
  dropout: 0.2            # 添加Dropout层

# 3. 使用早停
train:
  epochs: 50
  early_stop_patience: 10   # 早停轮数
```

---

## 🚀 四、迁移到新服务器指南

### 4.1 需要传输的文件
```bash
# 核心代码
Two-tower/src/train.py              # 训练脚本
Two-tower/src/casas/               # Casas数据包
  - dual_tower_model.py            # 模型定义
  - dataset.py                      # 数据集类
  - data_module.py                  # 数据模块
Two-tower/config_dual_tower.yml    # 配置文件

# 数据文件 (可选，大文件)
Two-tower/data/                    # 训练数据 (~200MB)

# 输出结果
Two-tower/src/Two-tower/dotproduct/ # 训练结果

# 依赖文件
requirements.txt                    # Python依赖
```

### 4.2 推荐的GPU配置

#### 方案A: 消费级GPU (适合快速实验)
```bash
# RTX 3060 12GB / RTX 4060 8GB
# 性价比高，适合个人研究
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

#### 方案B: 专业级GPU (适合大规模训练)
```bash
# RTX 4090 24GB / A100 40GB
# 大显存，可训练更大模型/更大batch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

#### 方案C: 多卡训练 (适合分布式)
```bash
# 2x RTX 4090 / 4x A100
# 需要修改代码支持DataParallel或DeepSpeed
```

### 4.3 GPU显存估算
```
模型参数: 85,633 (~0.35MB)
Batch Size=8 时的预估显存:

激活值 (forward):  ~500MB
梯度 (backward):  ~500MB
优化器状态 (Adam): ~1GB
─────────────────────────
总计:              ~2GB (保守估计)

建议配置:
- 最小: RTX 3060 12GB (batch_size=8 轻松)
- 推荐: RTX 4060 8GB 或更高 (batch_size=8-16)
- 最佳: RTX 4090 24GB (batch_size=32+)
```

### 4.4 环境安装步骤

#### Step 1: 创建虚拟环境
```bash
# 方法1: 使用现有venv (推荐)
python -m venv ~/pytorch_venv
source ~/pytorch_venv/bin/activate

# 方法2: 使用conda
conda create -n pytorch python=3.9
conda activate pytorch
```

#### Step 2: 安装PyTorch (GPU版本)
```bash
# 对于 CUDA 12.1 (RTX 40系列, A100, H100)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 对于 CUDA 11.8 (RTX 30系列, V100, A40)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 验证安装
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

#### Step 3: 安装其他依赖
```bash
# 核心依赖
pip install numpy pandas scipy pyyaml tqdm

# 可视化和工具
pip install matplotlib pillow tensorboard

# 项目依赖
pip install -r requirements.txt
```

### 4.5 快速迁移命令

#### 压缩传输
```bash
# 在原服务器
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu
tar -czvf two_tower_project.tar.gz \
    Two-tower/src \
    Two-tower/config_dual_tower.yml \
    requirements.txt \
    --exclude='Two-tower/data' \
    --exclude='*.pyc' \
    --exclude='__pycache__'

# 传输到新服务器 (使用scp)
scp two_tower_project.tar.gz user@new_server:/path/to/destination/
```

#### Git 传输 (推荐)
```bash
# 在GitHub创建新仓库
# 原服务器
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu
git init
git add Two-tower/src/*.py Two-tower/*.yml requirements.txt
git commit -m "Add Dual-Tower model v1.0"
git remote add origin https://github.com/YOUR_USERNAME/new_repo.git
git push -u origin main

# 新服务器
git clone https://github.com/YOUR_USERNAME/new_repo.git
```

---

## 📊 五、性能基准

### 5.1 训练时间 (CPU)
```
设备: CPU (无GPU)
Epoch时间: ~25分钟
总时间: 50 epochs ≈ 23小时
```

### 5.2 预期GPU加速
| GPU | 预计加速比 | Epoch时间 |
|-----|----------|---------|
| RTX 3060 | ~10x | ~2.5分钟 |
| RTX 4090 | ~30x | ~50秒 |
| A100 | ~50x | ~30秒 |

### 5.3 批量大小建议
```
RTX 3060 12GB:  batch_size=32-64
RTX 4060 8GB:   batch_size=16-32
RTX 4090 24GB:  batch_size=64-128
A100 40GB:      batch_size=128-256
```

---

## 🔧 六、后续优化建议

### 6.1 短期修复 (1-2天)
1. ✅ 修复数据划分 (时间相邻)
2. ✅ 添加Early Stopping
3. ✅ 添加Weight Decay

### 6.2 中期改进 (1周)
1. 🔄 添加Dropout
2. 🔄 尝试其他交互方式 (Concat, CrossAttention)
3. 🔄 学习率warmup

### 6.3 长期优化 (2-4周)
1. 📅 尝试其他模型 (iTransformer, DLinear)
2. 📅 集成学习 (Ensemble)
3. 📅 超参数搜索 (Optuna)

---

## 📁 七、文件清单

```
Smart-Home-Assistant-pushu/
├── requirements.txt              # 依赖列表
│
├── Two-tower/
│   ├── config_dual_tower.yml    # 配置文件 ⚠️重要
│   │
│   ├── src/
│   │   ├── train.py             # 训练入口
│   │   └── casas/
│   │       ├── dual_tower_model.py    # 模型定义
│   │       ├── dataset.py              # 数据集
│   │       └── data_module.py          # 数据模块
│   │
│   ├── data/                    # 训练数据
│   │   ├── data_2015_10LS_train.csv
│   │   ├── data_2015_10LS_val.csv
│   │   └── data_2015_10LS_test.csv
│   │
│   └── src/Two-tower/dotproduct/ # 训练结果
│       ├── training_history.csv
│       ├── training_history.json
│       ├── training_summary.json
│       ├── training_results.png   # 可视化
│       ├── model_config.json
│       └── checkpoints/
│           └── best_model.pt      # 最佳模型
│
└── README.md                    # 本文档
```

---

## 📞 联系方式

如有问题，请查看:
- `Two-tower/DOT_PRODUCT_MODIFICATION.md` - Dot Product修改记录
- `Two-tower/src/Two-tower/dotproduct/training_summary.json` - 训练摘要

---

*生成时间: 2026-02-09*
*最后更新: 2026-02-09*
