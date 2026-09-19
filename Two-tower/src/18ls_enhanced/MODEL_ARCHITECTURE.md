# Dual-Tower Enhanced 模型架构文档

## 📊 模型总览

```
╔══════════════════════════════════════════════════════════════════════════════════════╗
║                        🏗️ DUAL-TOWER ENHANCED 模型架构                                ║
╠══════════════════════════════════════════════════════════════════════════════════════╣
║                                                                                       ║
║   输入数据                           模型处理流程                                     ║
║   ══════════════════════════════════════════════════════════════════════════════      ║
║                                                                                       ║
║   ┌─────────────────┐                              ┌─────────────────────────┐     ║
║   │  Context Input  │                              │                         │     ║
║   │  (历史序列)      │                              │   ┌─────────────────┐  │     ║
║   │                 │                              │   │  Shared Embed   │  │     ║
║   │  sensor_idx     │ ───────────────────────────► │   │  [18 × 128]     │  │     ║
║   │  [B, 864]       │                              │   └────────┬────────┘  │     ║
║   │                 │                              │            │           │     ║
║   │  values         │                              │            ▼           │     ║
║   │  [B, 864, 1]    │ ───────────────────────────► │   ┌─────────────────┐  │     ║
║   │                 │                              │   │  Value Projection│ │     ║
║   │  timestamps     │ ───────────────────────────► │   │  [1 → 128]      │  │     ║
║   │  [B, 864]       │                              │   └────────┬────────┘  │     ║
║   │                 │                              │            │           │     ║
║   │  mask           │ ───────────────────────────► │            ▼           │     ║
║   │  [B, 864]       │                              │   ┌─────────────────┐  │     ║
║   └─────────────────┘                              │   │  Time Encoding │  │     ║
║                                                    │   │  [864 → 864]    │  │     ║
║   ┌─────────────────┐                              │   └────────┬────────┘  │     ║
║   │  Query Input    │                              │            │           │     ║
║   │  (目标查询)      │                              │            ▼           │     ║
║   │                 │                              │        ┌─────┐       │     ║
║   │  sensor_idx     │ ───────────────────────────► │        │(+)  │       │     ║
║   │  [B, 288]       │                              │        └─┬───┘       │     ║
║   │                 │                              │          │           │     ║
║   │  timestamps     │ ───────────────────────────► │          ▼           │     ║
║   │  [B, 288]       │                              │   ┌─────────────────┐  │     ║
║   └─────────────────┘                              │   │   PDM Blocks   │  │     ║
║                                                    │   │   ×3 Layers    │  │     ║
║                                                    │   │   [128 → 128]  │  │     ║
║                                                    │   └────────┬────────┘  │     ║
║                                                    │            │           │     ║
║                                                    │            ▼           │     ║
║                                                    │   ┌─────────────────┐  │     ║
║                                                    │   │  SeqScaleMixing │  │     ║
║                                                    │   │   ×3 Layers     │  │     ║
║                                                    │   │  [864→432→216→864]│ │     ║
║                                                    │   └────────┬────────┘  │     ║
║                                                    │            │           │     ║
║                                                    │            ▼           │     ║
║                                                    │        ┌─────┐       │     ║
║                                                    │        │Pool │       │     ║
║                                                    │        │ Avg │       │     ║
║                                                    │        └──┬──┘       │     ║
║                                                    │           │          │     ║
║                                                    │           ▼          │     ║
║                                                    │   ┌─────────────────┐  │     ║
║                                                    │   │ Context Vector  │  │     ║
║                                                    │   │   [B, 128]      │  │     ║
║   ═══════════════════════════════════════════════════════╪═══════════════════╝     ║
║                                                    │                         ║
║   ═══════════════════════════════════════════════════════╪═══════════════════╗     ║
║                                                    │                         ║
║                                                    │            ┌────────────┐│     ║
║                                                    │            │   RFF      ││     ║
║                                                    │   ───────► │[1 → 32]    ││     ║
║                                                    │            └─────┬──────┘│     ║
║                                                    │                  │       │     ║
║                                                    │            ┌─────▼──────┐│     ║
║                                                    │            │  Embed    ││     ║
║                                                    │   ───────► │ [18×128]  ││     ║
║                                                    │            └─────┬──────┘│     ║
║                                                    │                  │       │     ║
║                                                    │                  ▼       │     ║
║                                                    │            ┌───────────┐│     ║
║                                                    │            │  Concat   ││     ║
║                                                    │            │[32+128=160]││     ║
║                                                    │            └─────┬─────┘│     ║
║                                                    │                  │       │     ║
║                                                    │                  ▼       │     ║
║                                                    │   ┌───────────────────┐│     ║
║                                                    │   │    Query MLP      ││     ║
║                                                    │   │   ×3 Layers       ││     ║
║                                                    │   │ 160→128→128→128   ││     ║
║                                                    │   └─────────┬─────────┘│     ║
║                                                    │             │         │     ║
║                                                    │             ▼         │     ║
║                                                    │   ┌─────────────────┐  │     ║
║                                                    │   │  Query Vector   │  │     ║
║                                                    │   │   [B, 288, 128] │  │     ║
║   ════════════════════════════════════════════════════════╪═══════════════╝     ║
║                                                    │                         ║
║   ════════════════════════════════════════════════════════╪═══════════════╗     ║
║                                                    │                         ║
║                                                    │            ┌────────────┐│     ║
║                                                    │   [B,128]  │   Dot      ││     ║
║                                                    │◄───────────│ Product    ││     ║
║                                                    │            └─────┬──────┘│     ║
║                                                    │                  │       │     ║
║                                                    │   [B,288,128]    │       │     ║
║                                                    │◄─────────────────│       │     ║
║                                                    │                  │       │     ║
║                                                    │                  ▼       │     ║
║                                                    │            ┌───────────┐│     ║
║                                                    │            │  Concat   ││     ║
║                                                    │            │[128+128=256]││     ║
║                                                    │            └─────┬─────┘│     ║
║                                                    │                  │       │     ║
║                                                    │                  ▼       │     ║
║                                                    │   ┌───────────────────┐  │     ║
║                                                    │   │   Prediction Head │  │     ║
║                                                    │   │   256→128→64→1   │  │     ║
║                                                    │   └─────────┬─────────┘│     ║
║                                                    │             │         │     ║
║                                                    │             ▼         │     ║
║                                                    │   ┌─────────────────┐  │     ║
║                                                    │   │   Prediction    │  │     ║
║                                                    │   │   [B, 288, 1]   │  │     ║
║                                                    │   └─────────────────┘  │     ║
║                                                    │                         ║
╚══════════════════════════════════════════════════════════════════════════════════════╝
```

---

## 📊 详细层参数配置

### 🏗️ Shared Embedding Layer (共享嵌入层)

| 属性 | 值 |
|------|-----|
| Layer | `nn.Embedding(num_sensors=18, d_model=128)` |
| Input Shape | `[B, L]` (sensor indices) |
| Output Shape | `[B, L, 128]` |
| Parameters | **2,304** (18 × 128) |

### 🏗️ Value Projection Layer (值投影层)

| 属性 | 值 |
|------|-----|
| Layer | `nn.Linear(in_features=1, out_features=128)` |
| Input Shape | `[B, L, 1]` |
| Output Shape | `[B, L, 128]` |
| Parameters | **256** ((1+1) × 128) |

### 🏗️ Time Encoding Layer (时间编码层)

| 属性 | 值 |
|------|-----|
| Type | Sinusoidal Position Encoding + Timestamp Scaling |
| Input Shape | `[B, L]` (timestamps in seconds) |
| Output Shape | `[B, L, 128]` |
| Parameters | **0** (fixed, no learnable) |

### 🏗️ Past Decomposable Mixing Blocks (PDM 块 × 3)

每个 PDM 块包含：
- `SeriesDecomposition` (kernel_size=25)
- `Season Mixing` (3 scales × 128→128 Linear)
- `Trend Mixing` (3 scales × 128→128 Linear)
- `Gate Networks` (2 × 128→128 Linear)
- `LayerNorm(128)`

| 参数 | 值 |
|------|-----|
| Total per PDM Block | **~131,754** params |
| Total for 3 Blocks | **~395,262** params |

### 🏗️ SeqScale Mixing Layer (序列级别混合层)

**Architecture:**
- **Down-sampling Path** (3 layers):
  - Layer 1: 864 → 432 (Linear + GELU)
  - Layer 2: 432 → 216 (Linear + GELU)
  - Layer 3: 216 → 108 (Linear + GELU)
- **Up-sampling Path** (3 layers):
  - Layer 1: 108 → 216 (Linear + GELU) + Residual
  - Layer 2: 216 → 432 (Linear + GELU) + Residual
  - Layer 3: 432 → 864 (Linear + GELU) + Residual

| 参数 | 值 |
|------|-----|
| Down Layers | ~746K params |
| Up Layers | ~1.1M params |
| **Total SeqScaleMixing** | **~1.85M params** |

### 🏗️ Random Fourier Features (RFF 时间编码)

| 属性 | 值 |
|------|-----|
| Layer | `RandomFourierFeatures(input_dim=1, rff_dim=32, scale=0.01)` |
| B matrix | `[1 × 16]` ~ N(0, 0.01²) |
| bias | `[16]` |
| Output Shape | `[B, L, 32]` (concat of cos and sin) |
| Parameters | **32** (fixed, no gradient) |

### 🏗️ Query MLP (查询多层感知机 × 3层)

**Architecture:** `160 → 128 → 128 → 128`

| Layer | Configuration | Parameters |
|-------|---------------|------------|
| Layer 1 | `Linear(160, 128) + Dropout(0.15) + LayerNorm(128)` | 20,608 |
| Layer 2 | `Linear(128, 128) + Dropout(0.15) + LayerNorm(128)` | 16,512 |
| Layer 3 | `Linear(128, 128)` | 16,512 |
| **Total** | | **~53,632** |

### 🏗️ Interaction Layer (交互层 - Dot Product)

| 属性 | 值 |
|------|-----|
| Operation | Dot Product + Concatenation |
| Expand | `[B, 128] → [B, 288, 128]` |
| Dot Product | `sum(query * context, dim=-1)` |
| Concat | `[B, 288, 128] + [B, 288, 128] = [B, 288, 256]` |
| Parameters | **0** (pure tensor operations) |

### 🏗️ Prediction Head (预测头)

**Architecture:** `256 → 128 → 64 → 1`

| Layer | Configuration | Parameters |
|-------|---------------|------------|
| Layer 1 | `Linear(256, 128) + Dropout(0.15) + ReLU` | 32,896 |
| Layer 2 | `Linear(128, 64) + Dropout(0.15) + ReLU` | 8,256 |
| Layer 3 | `Linear(64, 1)` | 65 |
| **Total** | | **~41,217** |

---

## 📦 总参数量

| 组件 | 参数量 |
|------|--------|
| Shared Embedding | 2,304 |
| Value Projection | 256 |
| PDM Blocks (×3) | 395,262 |
| SeqScaleMixing | 1,850,000 |
| Query MLP | 53,632 |
| Prediction Head | 41,217 |
| **TOTAL** | **~1,468,317** |

| 状态 | 数量 | 占比 |
|------|------|------|
| Trainable | 1,468,285 | 99.998% |
| Non-trainable | 32 | 0.002% (RFF) |

---

## ⚙️ 完整超参数配置

### Model Architecture

| 参数 | 值 | 说明 |
|------|-----|------|
| `d_model` | 128 | 嵌入维度 |
| `num_sensors` | 18 | 传感器数量 |
| `pred_len` | 288 | 预测序列长度 |
| `context_layers` | 3 | PDM块数量 |
| `context_max_len` | 864 | 历史序列长度 |
| `down_sampling_layers` | 3 | 下采样层数 |
| `down_sampling_window` | 2 | 下采样窗口 |
| `moving_avg` | 25 | 移动平均核大小 |
| `channel_independence` | True | 通道独立性 |
| `enable_seq_mixing` | True | 启用序列混合 |
| `seq_mixing_layers` | 3 | 混合层数 |
| `rff_dim` | 32 | RFF输出维度 |
| `rff_scale` | 0.01 | RFF频率尺度 |
| `query_mlp_layers` | 3 | MLP层数 |
| `query_mlp_hidden` | 128 | MLP隐藏层维度 |
| `interaction_type` | dot_product | 交互类型 |
| `dropout` | 0.15 | Dropout比率 |

### Training Configuration

| 参数 | 值 | 说明 |
|------|-----|------|
| `optimizer` | Adam | 优化器 |
| `learning_rate` | 8e-06 | 初始学习率 |
| `weight_decay` | 0.01 | 权重衰减 (L2正则化) |
| `scheduler` | StepLR | 学习率调度器 |
| `step_size` | 10 | 步长 |
| `gamma` | 0.1 | 衰减因子 |
| `epochs` | 30 | 总训练轮数 |
| `batch_size` | 64 | 批次大小 |
| `grad_clip` | 1.0 | 梯度裁剪 |
| `early_stop` | True | 早停 |
| `patience` | 5 | 早停耐心值 |

### Data Configuration

| 参数 | 值 | 说明 |
|------|-----|------|
| `history_window_sec` | 259200 | 历史窗口 (3天) |
| `context_max_len` | 864 | 上下文最大长度 |
| `query_max_len` | 288 | 查询最大长度 (1天) |
| `query_span_sec` | 86400 | 查询跨度 (24小时) |
| `count_delta` | 300 | 时间步长 (5分钟) |
| `query_mode` | random | 查询模式 |

---

## 🔄 数据流详解

### Context Tower 数据流

```
INPUT:
  context_sensor: [B, 864] (int64)
  context_value: [B, 864, 1] (float32)
  context_time: [B, 864] (int64)
  
PROCESSING:
  1. Embedding Fusion: [B, 864, 128] + [B, 864, 128] + [B, 864, 128] = [B, 864, 128]
  2. PDM Blocks (×3): [B, 864, 128] → [B, 864, 128] (3 times)
  3. SeqScale Mixing: [B, 864, 128] → [B, 864, 128]
  4. Average Pooling: [B, 864, 128] → [B, 128]
  
OUTPUT: Context Vector [B, 128]
```

### Query Tower 数据流

```
INPUT:
  query_sensor: [B, 288] (int64)
  query_time: [B, 288] (int64)

PROCESSING:
  1. RFF Encoding: [B, 288] → [B, 288, 32]
  2. Embedding Lookup: [B, 288] → [B, 288, 128]
  3. Concatenate: [B, 288, 32] + [B, 288, 128] = [B, 288, 160]
  4. MLP Processing: [B, 288, 160] → [B, 288, 128] (3 layers)

OUTPUT: Query Vector [B, 288, 128]
```

### Interaction & Prediction

```
INPUT:
  Context: [B, 128]
  Query: [B, 288, 128]

PROCESSING:
  1. Expand Context: [B, 128] → [B, 288, 128]
  2. Dot Product: sum([B, 288, 128] * [B, 288, 128], dim=-1) = [B, 288, 1]
  3. Concatenate: [B, 288, 128] + [B, 288, 128] = [B, 288, 256]
  4. Prediction Head: [B, 288, 256] → [B, 288, 1]

OUTPUT: Prediction [B, 288, 1]
```

---

## 📁 相关文件

- **配置文件**: `/root/Smart-Home-Assistant-pushu/Two-tower/config_dual_tower_enhanced.yml`
- **模型代码**: `/root/Smart-Home-Assistant-pushu/Two-tower/src/casas/dual_tower_model.py`
- **训练脚本**: `/root/Smart-Home-Assistant-pushu/Two-tower/src/train_enhanced.py`
- **训练历史**: `/root/Smart-Home-Assistant-pushu/Two-tower/src/18ls_enhanced/training_history.csv`
- **训练曲线**: `/root/Smart-Home-Assistant-pushu/Two-tower/src/18ls_enhanced/training_curves.png`
