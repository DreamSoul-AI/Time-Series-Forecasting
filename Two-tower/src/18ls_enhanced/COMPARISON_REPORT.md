# Dual-Tower Enhanced vs TimeMixer 对比报告

## 📊 训练配置对比

| 配置项 | Dual-Tower Enhanced | TimeMixer |
|--------|---------------------|-----------|
| **参数量** | 1,468,317 | 4,960,674 |
| **d_model / hidden_size** | 128 | 64 |
| **序列混合** | ✅ SeqScaleMixing | ✅ MultiScale Mixing |
| **Context Layers** | 3 | 3 (PDM Blocks) |
| **学习率** | 8e-6 → 8e-7 | 8e-6 → 8e-7 |
| **Batch Size** | 64 | 64 |
| **训练 Epochs** | 12 (Early Stop) | 20 |

## 📈 性能对比

| 指标 | Dual-Tower Enhanced | TimeMixer | 差异 |
|------|---------------------|-----------|------|
| **最佳 Val Loss** | 3.3821 | **0.2572** | 13.1x |
| **最终 Train Loss** | 2.1475 | **0.7026** | 3.1x |
| **最终 Val Loss** | 5.4389 | **0.2572** | 21.1x |
| **过拟合比率** | 2.53 | **1.02** | 2.5x |
| **最佳 Epoch** | 7 | 20 | - |

## 📉 训练曲线分析

### Dual-Tower Enhanced
```
Epoch 1: Train=2.71, Val=3.42
Epoch 7: Train=2.66, Val=3.38  ← 最佳
Epoch 12: Train=2.15, Val=5.44  ← 严重过拟合
```

**问题**：
- Epoch 10 学习率下降后，验证损失从 3.38 飙升到 5.25
- 过拟合比率达到 2.53（验证损失是训练损失的 2.5 倍）
- 模型容量增加后更容易过拟合

### TimeMixer
```
Epoch 1: Train=127.74, Val=70.75
Epoch 10: Train=0.94, Val=0.38
Epoch 20: Train=0.70, Val=0.26  ← 最佳
```

**优势**：
- 验证损失持续下降，没有过拟合
- 过拟合比率稳定在 1.0 左右
- Loss 下降更加平滑

## 🔍 核心差异分析

### 1. 架构差异

| 组件 | Dual-Tower | TimeMixer |
|------|------------|-----------|
| **历史编码** | PDM + SeqMixing | MultiScale PDM |
| **查询编码** | RFF + MLP | 直接使用时间嵌入 |
| **交互方式** | Dot Product + Concat | 端到端序列 |
| **预测方式** | Context × Query | 直接预测 |

### 2. 为什么 TimeMixer 表现更好？

1. **端到端序列建模**
   - TimeMixer 直接在序列维度上进行建模
   - Dual-Tower 需要将序列压缩为固定维度向量

2. **MultiScale 策略**
   - TimeMixer: 864 → 288 → 96 → 32 多尺度
   - Dual-Tower: 只有 864 → 288 → 96 下采样

3. **特征融合方式**
   - TimeMixer: 季节性 + 趋势性 分层混合
   - Dual-Tower: 简单的元素相加 + Dot Product

## 💡 改进建议

### Dual-Tower 改进方向

1. **增加更多正则化**
   - Dropout: 0.15 → 0.3
   - Weight Decay: 0.01 → 0.1

2. **减少模型复杂度**
   - d_model: 128 → 64
   - seq_mixing_layers: 3 → 2

3. **改进序列混合**
   - 类似于 TimeMixer 的 MultiScaleSeason/Trend Mixing
   - 增加残差连接

4. **调整学习率策略**
   - 移除 StepLR，使用 Cosine Annealing
   - 降低初始学习率: 8e-6 → 5e-6

## 📁 输出文件

- `training_history.csv` - 训练历史
- `training_curves.png` - 训练曲线图
- `best_model.pt` - 最佳模型权重
- `model_config.json` - 模型配置
