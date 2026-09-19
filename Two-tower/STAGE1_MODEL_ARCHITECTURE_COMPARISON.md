# Stage 1/2 模型架构对比说明

> 目的：把 HH101 M2M Stage 1/2 各实验变体（**MAHV 基线 / M1 / M2 / QT / M3**）在架构上的差异讲清楚。  
> 对应代码：`src/casas/dual_tower_model.py`、`src/casas/time_features.py`  
> 对应配置：`configs/hh101_m2m_stage1_*.yml`  
> 实验数字见：`EXPERIMENT_LOG.md`

---

## 1. 一句话总览

| 变体 | 改什么 | 不改什么 |
|---|---|---|
| **MAHV 基线** | 交互 = metadata-attention hypernetwork（当前最优） | 弱 query 塔 + TimeMixer context |
| **M1 late fusion** | 交互换成「context 池化后广播」 | 同数据、同塔、同训练预算 |
| **M2 cross-attention** | 交互换成标准单层 Q←C content CA | query 塔仍是弱塔 |
| **QT** | **保留 MAHV**，只升级 query 塔 | 交互仍是 MAHV |
| **M3** | M2 的 CA + 门控残差 + QT 那套 query 升级 | 交互仍是 content CA（非 MAHV） |

核心对照轴只有两条：

1. **交互原语**（MAHV vs late fusion vs 标准 CA）  
2. **Query 塔强弱**（原弱塔 vs QT 升级）

---

## 2. 所有变体共享的 Dual-Tower 骨架

```
                    ┌─────────────────────────┐
  历史事件流  ──►   │  Context Tower           │ ──► context_hidden [B, L, D]
  (sensor,value,t)  │  TimeMixer (full)        │      context_vec   [B, D]  (池化)
                    └─────────────────────────┘
                                      │
                                      ▼
                              ┌───────────────┐
                              │  Interaction  │  ← 各变体差异主要在这里
                              │  / Decoder    │
                              └───────────────┘
                                      ▲
                    ┌─────────────────┴───────┐
  未来 query  ──►   │  Query Tower             │ ──► query_vec [B, N, D]
  (sensor, t_q)     │  device + time (+可选升级)│
                    └─────────────────────────┘
                                      │
                                      ▼
                              prediction [B, N, 1]
```

### 2.1 任务设定（不变）

| 项 | 值 |
|---|---|
| 数据 | HH101，15 个 LS 光照设备，full precision |
| Context | 过去 6h 事件流，`context_max_len=2149` |
| Query | 未来 30min 全部事件，`query_max_len / pred_len=548` |
| 归一化 | per-device z-score（仅用训练集统计量） |
| 损失 | MSE（regression only） |
| `d_model` | 64 |
| Context backbone | `timemixer_full`（2 layers, down_sampling 3×） |
| Query 输入模式 | `explicit_future`：每个 token = 目标设备 + 目标时间 |

### 2.2 默认弱 Query 塔（MAHV / M1 / M2 共用）

对每个 query token：

1. **Device embedding**：`SharedDeviceEmbedding(sensor_idx)` → `[D]`
2. **Time embedding**：共享的 `TimeFeatureEncoder(query_time, anchor_time)` → `[D]`
3. 相加得 `query_vec`，再过 **2 层 Residual MLP** + LayerNorm

时间特征（`TimeFeatureEncoder`）默认拼：

- 相对时间（相对 anchor 归一化）
- signed-log 相对时间
- hour / weekday 的 sin-cos
- **RFF**（Random Fourier Features，见 §6）：`rff_dim=16` → 32 维 sin/cos

**没有** query 之间的 self-attention，**没有**专门的 Δt 分桶 embedding；RFF 频率默认**冻结**。

### 2.3 Context 塔（所有变体共用）

TimeMixer 编码整段历史事件 → `context_hidden [B, L, D]`，并得到池化向量 `context_vec [B, D]`。  
交互发生在**塔顶**（方案 A：final-layer interaction），不破坏两塔在编码阶段的解耦。

---

## 3. MAHV 基线（当前最优）

**配置要点**

```yaml
prediction_mode: query_decoder
query_decoder_mode: metadata_attention_hypernetwork
metadata_attn_direct_score: true
metadata_attn_score_transform: masked_zscore
metadata_attn_use_value: true
# query 塔：默认弱塔（无 QT 三项）
```

**路径**：`query_decoder`，不是 `interaction_head`。

### 3.1 在算什么

MAHV（Metadata-Attention Hypernetwork）用 **layout metadata**（设备 + 时间 + 可选原始 value）去给每个 query 生成一组对 context 位置的**时序权重**，再用这组权重聚合 **content**（`context_hidden`），最后线性头出标量。

```
对每个 query n、每个 context 位置 ℓ：

1) metadata_ℓ = DeviceEmb(sensor_ℓ) + TimeEnc(t_ℓ) + ValueProj(value_ℓ)
2) scores_{n,ℓ} = (Q_proj(query_n) · K_proj(metadata_ℓ)) / √D
3) 对 scores 做 masked_zscore（只在有效 token 上标准化）
4) W = scale * HyperLinear( LayerNorm(zscore(scores)) )   # [B, N, L]
5) decoded_n = Σ_ℓ  context_hidden_ℓ · W_{n,ℓ}
6) pred_n = Linear(decoded_n)
```

要点：

| 设计点 | 含义 |
|---|---|
| **Key 用 metadata，Value 用 content** | 检索「像不像这个 query 该看的事件」，聚合仍用 TimeMixer 表征 |
| **`direct_score` + `masked_zscore`** | 不是标准 softmax attention；对 mask 外位置做 z-score 再经超网络线性层 |
| **Hypernetwork** | `HyperLinear` 把 score 分布映射成最终权重（初始化为零，训练初期接近「无修正」） |
| **Query-conditioned** | 每个未来 (device, time) 有自己的权重行，不是全局一份摘要 |

与标准 content CA 的本质差别：**谁当 Key**——MAHV 用 device/time/value 布局信息；M2 用 TimeMixer 的 `context_hidden`。

### 3.2 结果锚点

- val pooled nRMSE ≈ **0.6828**（seed 2）
- 明确优于常数 `train_mean`（0.8150）

---

## 4. M1：Late Fusion（`context_broadcast`）

**配置要点**

```yaml
prediction_mode: interaction_head
interaction_mode: context_broadcast
# 无 MAHV；无 QT 升级
```

**类**：`ContextBroadcastInteraction`

### 4.1 在算什么

```
1) c = masked_mean_pool(context_hidden)     # [B, D]，整段历史一个向量
2) 对每个 query：h_n = q_n + LN(c)          # 同一 c 广播给所有 N 个 query
3) h_n = FFN(h_n);  pred_n = Linear(h_n)
```

### 4.2 架构含义

- **有** context 信息，但**没有** query-conditioned retrieval。  
- 「客厅 1 分钟后的灯」和「卧室 25 分钟后的灯」看到的历史摘要完全相同。  
- 文档里的 late fusion / 全局摘要基线，用来回答：单靠一份共享 summary，比常数好多少？

### 4.3 结果

- val pooled nRMSE ≈ **0.7949**  
- 略好于 `train_mean`（0.8150）→ context 有增量，但远弱于 MAHV。

---

## 5. M2：标准单层 Cross-Attention

**配置要点**

```yaml
prediction_mode: interaction_head
interaction_mode: cross_attention
interaction_layers: 1          # 默认
interaction_gated_residual: false
# query 塔仍是弱塔
```

**类**：`CrossAttentionInteraction`

### 5.1 在算什么

```
Q = LN(query_tokens)      # [B, N, D]
K,V = LN(context_hidden)  # [B, L, D]

attn_out = MultiheadAttention(Q, K, V, key_padding_mask=context_mask)
h = query_tokens + Dropout(attn_out)   # 普通残差，无门控
h = FFN(h);  pred = Linear(h)
```

实现细节：

- `out_proj` 小方差初始化（`std=1e-3`），训练初期 CA 是小扰动。  
- **Content CA**：K/V 都是 `context_hidden`，不是 metadata。  
- **单层**；无相对时间 bias；无 ControlNet 式中层注入。

### 5.2 和 M1 / MAHV 的对照目的

| 对比 | 隔离的问题 |
|---|---|
| M2 vs M1 | query-conditioned retrieval 是否优于共享摘要？ |
| M2 vs MAHV | 同位置换交互原语，标准 CA 能否替代 MAHV？ |

### 5.3 结果

- val pooled nRMSE ≈ **0.8640**（最差）  
- 输给 M1，也输给 `train_mean`。  
- 文档假设「M2 > M1」在本设定下**不成立**；嫌疑包括 padding 污染的 content key、弱 query 等（见实验日志「未修问题」）。

---

## 6. QT：MAHV + Query 塔升级

**配置**：`hh101_m2m_stage1_QT_mahv_upgraded_query.yml`

```yaml
# 交互：与 MAHV 基线相同
prediction_mode: query_decoder
query_decoder_mode: metadata_attention_hypernetwork
metadata_attn_*: ...   # 同基线

# 仅打开 query 侧三项
time_rff_trainable: true
query_use_delta_embedding: true
query_self_attention_layers: 1
```

**目的**：在**最好交互不动**的前提下，单独量「加强 query 编码器」的贡献（文档 §4.3）。

### 6.1 改动 A：可训练 RFF

**RFF（Random Fourier Features）**是什么：

用一组频率 \(\omega_k\) 把相对时间（小时）映成：

\[
\big[\sin(\omega_k\, t),\; \cos(\omega_k\, t)\big]_{k=1}^{K},\quad K=\texttt{rff\_dim}=16
\]

再与其它时间特征拼接，经 MLP → `d_model`。

| | 原版 MAHV | QT |
|---|---|---|
| `rff_freq` | `buffer`，随机初始化后**冻结** | `nn.Parameter`，**可学习** |
| 学什么 | 只学投影 MLP | 频率尺度 + 投影一起学 |

两边**都有 RFF**；QT 不是新加 RFF，而是把频率从死的改成可学的。

### 6.2 改动 B：Δt 分桶 Embedding

```yaml
query_use_delta_embedding: true
query_delta_num_buckets: 16      # 默认
query_delta_max_sec: 1800.0      # 30min，与 query 窗一致
```

对每个 query：

\[
\Delta t = \mathrm{clamp}(t_q - t_{\mathrm{anchor}},\, 0)
\]

在 \((0,\, 1800]\) 上用 **log 间距**切桶（`expm1(linspace(0, log1p(max)))`），查 `nn.Embedding` 加到 `query_vec` 上。

与已有连续相对时间 / RFF 的差别：多一个**离散 horizon 槽位**信号，强调「这是 2 分钟后还是 25 分钟后」的类别结构。

### 6.3 改动 C：Query Self-Attention（1 层）

在 MLP 之后，对 **同一窗口内的 query tokens** 做一层 `QuerySelfAttentionBlock`：

```
norm → MultiheadSelfAttention(Q=K=V=query_tokens, mask=query_padding)
→ 残差 → FFN
```

意图：建模同一 30min 窗内、不同 (device, time) query 之间的一致性（例如多灯联动、平滑轨迹）。  
`out_proj` 同样小初始化，避免初期打乱表示。

### 6.4 QT 前向顺序（query 侧）

```
device_emb + time_emb(+trainable RFF)
  + delta_bucket_emb(Δt)          # 新增
  → MLP × 2 → LN
  → Self-Attn × 1                 # 新增
  → MAHV decoder（与基线相同）
```

### 6.5 结果

- val pooled nRMSE ≈ **0.70** 量级，**未超过** MAHV 基线 0.6828。  
- 训练更慢、best epoch 更晚。  
- 解读：当前瓶颈更像在**交互原语**，而不是 query 塔太弱。

---

## 7. M3：门控 CA + 升级 Query（混合消融）

**配置**：`hh101_m2m_stage1_M3_gated_upgraded_query.yml`

```yaml
prediction_mode: interaction_head
interaction_mode: cross_attention
interaction_gated_residual: true   # 相对 M2
time_rff_trainable: true           # 相对 M2
query_use_delta_embedding: true
query_self_attention_layers: 1
```

门控残差（文档 §4.4）：

\[
\tilde{Q} = \mathrm{Attn}(Q, C),\quad
g = \sigma(W_g [Q \| \tilde{Q}] + b_g),\quad
Q' = Q + g \odot \tilde{Q}
\]

**注意**：M3 =「换交互细节」+「升级 query」绑在一起，**不是**干净单因素消融。读数时不要单独归因于门控或 query。  
（若要干净结论，需另开「仅 gate」或「仅 query + M2」行。）

历史结果：val ≈ **0.8338**，仍远差于 MAHV。

---

## 8. 架构对照总表

| 模块 | MAHV 基线 | M1 | M2 | QT | M3 |
|---|---|---|---|---|---|
| Context 塔 | TimeMixer | 同 | 同 | 同 | 同 |
| Query：device+time+MLP | ✓ | ✓ | ✓ | ✓ | ✓ |
| Query：可训练 RFF | ✗ | ✗ | ✗ | ✓ | ✓ |
| Query：Δt 分桶 emb | ✗ | ✗ | ✗ | ✓ | ✓ |
| Query：self-attn | ✗ | ✗ | ✗ | 1 层 | 1 层 |
| 交互类型 | **MAHV 权重聚合** | **池化广播** | **content CA** | **MAHV** | **content CA + gate** |
| `prediction_mode` | `query_decoder` | `interaction_head` | `interaction_head` | `query_decoder` | `interaction_head` |
| Key 来源 | metadata (dev+time+val) | （无 token attn） | `context_hidden` | metadata | `context_hidden` |
| Value / 聚合对象 | `context_hidden` | `context_vec` 广播 | `context_hidden` | `context_hidden` | `context_hidden` |
| 每个 query 是否看到不同 context | ✓ | ✗（同一摘要） | ✓ | ✓ | ✓ |
| val nRMSE **pre-fix** (seed2) | 0.6828 | 0.7949 | 0.8640 | ~0.70 | ~0.83 |
| val nRMSE **post-fix** | **0.6634 ± 0.0074**（3 seeds） | 0.7593 | 0.7640 | 未重跑 | 未重跑 |

> ⚠️ **pre-fix 数字已作废，不得用于结论**。2026-08-16 修复两处数值 bug（E0）后全部基线重跑：TimeMixer 归一化统计量跳过 padding；时间原点对齐真实日历。M2 受益最大（−0.100），**从「输常数基线」变为「赢常数基线」**，原「标准 CA 在本任务完全无效」的结论作废。常数基线 0.8150 不变。QT/M3 未重跑，其 pre-fix 数字仅供参考，不可与 post-fix 行同表比较。

---

## 8.1 E2 机制归因（2026-08-19，post-fix）

从 MAHV 出发每次只拆一个部件，定位 MAHV 与标准 CA 的差距来源：

| 变体 | 序列维 L×L | 分数归一化 | Key 来源 | val nRMSE |
|---|---|---|---|---|
| MAHV（完整） | 有（零初始化） | masked z-score | 元信息 | **0.6634 ± 0.0074** |
| L1' | **无** | masked z-score | 元信息 | 0.7076 |
| L2 | 有 | **softmax** | 元信息 | 0.7110 |
| L3 | 有 | softmax | **内容 H** | 0.7102 |

单因素效应：

1. **序列维 L×L 混合：+0.044** —— 导师「内积要在 sequence 维再加工」的猜想**成立**；
2. **masked z-score → softmax：+0.048** —— 可负权检索 vs 凸组合，量级与因素 1 相当；
3. **元信息 Key → 内容 Key：+0.0008** —— 噪声内，**无贡献**。

三个退化变体全部落在 0.708–0.711 的窄带内，说明两个机制并非可叠加的增量，而是**破坏任一个即退化到同一「弱检索」水平**。

> 🔴 **claim 撤回**：原「Key 用元信息而非内容，对内容表征质量更鲁棒」（增量点 2）**已被本组实验证伪**。该假设成立的前提是内容表征被 padding 污染；E0 修复后内容表征已足够干净，L2 vs L3 仅差 0.0008。
>
> **替代解释**：MAHV 优于 M2（0.663 vs 0.764）源于 (a) masked z-score 允许**负权检索**、(b) 权重在**序列维再做一次可学习混合**——M2 两者皆无，与 Key 来源无关。

---

## 9. 数据流示意（便于写周报 / 对导师讲）

### 9.1 M1

```
Context ──pool──► c ──broadcast──► (+) ──FFN──► pred
Query  ───────────────────────────►
```

### 9.2 M2 / M3

```
Query  ──Q──┐
            ├─ MultiheadAttn ──(+ gate?)── FFN ──► pred
Context ─K/V┘
```

### 9.3 MAHV / QT

```
Query  ──Q_proj──┐
                 ├─ scores ── masked_zscore ── HyperLinear ──► W [N×L]
Metadata(C)─K_proj┘
Content(C) ─────────────────────────────────── weighted sum ──► Linear ──► pred
```

---

## 10. 配置文件索引

| 变体 | Config |
|---|---|
| M1 | `configs/hh101_m2m_stage1_M1_late_fusion.yml` |
| M2 | `configs/hh101_m2m_stage1_M2_cross_attention.yml` |
| QT | `configs/hh101_m2m_stage1_QT_mahv_upgraded_query.yml` |
| M3 | `configs/hh101_m2m_stage1_M3_gated_upgraded_query.yml` |
| MAHV 基线 | 历史 run（服务器 B/C）：`metadata_attention_hypernetwork` + `masked_zscore`；逻辑见 `DualTowerModel` 中 `query_decoder_mode` |

关键实现类：

| 组件 | 类 / 函数 |
|---|---|
| Query 塔 | `QueryTower` |
| 时间编码 / RFF | `TimeFeatureEncoder`（`time_features.py`） |
| Late fusion | `ContextBroadcastInteraction` |
| 标准 CA | `CrossAttentionInteraction` |
| Query SA | `QuerySelfAttentionBlock` |
| MAHV 权重 | `_metadata_attention_temporal_weight` |
| 总前向 | `DualTowerModel.forward` |

---

## 11. 读结果时的注意点

1. **M1/M2/M3 与 MAHV 的 `prediction_mode` 不同**（`interaction_head` vs `query_decoder`），但对照的是「塔顶如何融合 context」，实验设计上视为同位置替换交互原语。  
2. **QT 不是另一种交互**，是 MAHV + 更强 query；和 M2 比时不要混成「QT vs CA」。  
3. **M3 因素不纯**，周报里建议标成 exploratory。  
4. ~~全系列仍共享未修问题（日历相位、TimeMixer padding 进 Normalize）~~ —— **已于 2026-08-16 修复（E0）**，见 §8 表下说明。引用任何 pre-fix 数字必须标注 "pre-fix"。  
5. 主指标：**val pooled nRMSE**；宏观设备均值、raw RMSE 见 `EXPERIMENT_LOG.md`。  
6. **判定显著性以 seed 带宽为准**：MAHV 3 seeds 标准差 0.0074，差距小于此值一律记「平」（E1 换 TimeMixer Query 骨干仅差 0.001，即属此类）。

---

## 12. 给导师的四句压缩版（2026-08-19 更新）

1. **双塔骨架固定**：TimeMixer 看历史，轻量 query 塔编码 (device, time)，差异几乎全在塔顶融合。  
2. **先修数值再下结论**：padding 进归一化统计量 + 日历相位错位两个 bug 修复后，三条基线全部改善，M2 从 0.864→0.764（**从输常数变为赢常数**），原「标准 CA 无效」结论作废。  
3. **机制已归因到具体部件**：MAHV 领先来自「序列维 L×L 再混合（+0.044）」与「masked z-score 负权检索（+0.048）」两个近似等权、缺一不可的机制；**Key 用元信息还是内容几乎无差别（+0.0008），我们原先的这条 claim 被自己的实验证伪**。  
4. **Query 塔不是瓶颈，已两次独立验证**：QT 三件套无收益（pre-fix），换 TimeMixer 骨干同样打平（post-fix，0.6644 vs 0.6634±0.0074）——应继续投在 context / 交互侧。
