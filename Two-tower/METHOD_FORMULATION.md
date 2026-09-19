# Dual-Tower 事件流预测：方法与架构细节

> 目标：不看代码就能明白每个模型变体在算什么、张量怎么一步步变换。
> 代码：`Two-tower/src/casas/dual_tower_model.py`、`time_features.py`
> 实验数字：`EXPERIMENT_LOG.md`
>
> 全文约定：`B`=batch(64)，`L`=历史长度(≤2149)，`N`=提问数(≤548)，`D`=隐藏维度(64)。

---

## 1. 任务：给历史事件流，预测未来任意 (设备, 时刻) 的读数

```
 过去 6 小时                        锚点 t0            未来 30 分钟
 ├──────────────────────────────────┤├──────────────────┤
 │  全屋 15 个光照传感器的事件流      ││  真实发生的事件    │
 │  每条 = (设备, 时刻, 读数)         ││  只给 (设备, 时刻) │
 │  ≤ 2149 条  → Context             ││  ≤ 548 条 → Query │
 └──────────────────────────────────┘└──────────────────┘

 要求：对每个 Query，输出该设备在该时刻的读数（1 个数）
```

### 1.1 数据长什么样（真实样例）

原始事件流（CASAS HH101 一段）：

| 设备 | 时刻 | 读数(光照) |
|---|---|---|
| LS002 | 18:05:31 | 12.0 |
| LS007 | 18:05:47 | 3.0 |
| LS002 | 18:06:02 | 14.0 |
| ... | ... | ... |

进模型前变成 5 个张量（右侧 padding 到固定长度，配掩码）：

| 张量 | 形状 | 内容 |
|---|---|---|
| `context_sensor` | [B, 2149] | 每条历史事件的设备编号 |
| `context_time` | [B, 2149] | 每条历史事件的时间戳（秒） |
| `context_value` | [B, 2149, 1] | 每条历史事件的读数（已标准化） |
| `context_mask` | [B, 2149] | True=补零位（padding）。**80%+ 是 padding** |
| `query_sensor / query_time` | [B, 548] | 每个提问的设备编号 / 未来时刻 |
| 训练目标 `target` | [B, 548] | 每个提问处的真实读数（标准化后） |

- 标准化：每个设备减自己的均值、除自己的标准差（统计量只来自训练集）。
- 损失：MSE，只在有效提问上计算。
- 主指标 **val nRMSE**（越小越好）。参考线：恒预测训练均值 = **0.8150**，模型必须打赢它。

---

## 2. 总体架构：不对称双塔，只在顶部融合一次

```
 context_sensor/time/value                  query_sensor/time
   [B,2149] / [B,2149,1]                       [B,548]
        │                                          │
        ▼                                          ▼
 ┌─────────────────┐                       ┌─────────────────┐
 │  Context 塔      │                       │  Query 塔        │
 │  TimeMixer       │                       │  查表 + 小 MLP    │
 │  ≈ 29M 参数      │                       │  < 0.5M 参数     │
 └────────┬────────┘                       └────────┬────────┘
          │                                          │
          ▼                                          ▼
   H  [B, 2149, 64]                           Q  [B, 548, 64]
   每条历史事件一个向量                        每个提问一个向量
          │                                          │
          └──────────────┬───────────────────────────┘
                         ▼
              ┌─────────────────────┐
              │      顶部融合层       │ ← 五个变体唯一不同的地方
              └──────────┬──────────┘
                         ▼
                 预测 [B, 548, 1]
```

三个要点：

1. **两塔不等大**：Context 塔约 29M，Query 塔加融合层合计不到 0.5M。
2. **两塔编码时互相看不见**，只在顶部融合一次；没有逐层交互（那是方案 B，代码留了开关、没跑）。
3. 五个变体**数据、训练预算、Context 塔全部相同**，只换顶部融合层（QT/M3 另外加强 Query 塔，下面标 ★）。

---

## 3. 共享组件（先看懂这两个，后面全用它们）

### 3.1 时间编码器 TimeEnc：时间戳 → 64 维向量

Context 和 Query **共用同一个模块**。输入一列时间戳，输出一列向量：

```
 时间戳 t  [B, L]
    │  以锚点 t0 为参考：Δ = t − t0
    ▼
 ┌────────────────────────────────────────────┐
 │ 拼 5 组特征（共 38 个数）：                   │
 │  ① 相对时间 Δ（归一化）              1 个    │
 │  ② log 压缩的 Δ（近期分辨率高）       1 个    │
 │  ③ 几点钟: sin/cos(24h 周期)         2 个    │
 │  ④ 星期几: sin/cos(7天 周期)         2 个    │
 │  ⑤ RFF: 16 个频率 × sin/cos        32 个    │
 └────────────────────┬───────────────────────┘
                      ▼
        2 层 MLP + LayerNorm  →  [B, L, 64]
```

**RFF（Random Fourier Features）**：随机取 16 个频率 $\omega_1..\omega_{16}$，对 Δ（小时）算 $\sin(\omega_k\Delta),\cos(\omega_k\Delta)$。直觉：**16 把粗细不同的尺子一起量时间**，短节奏长节奏都能刻画。
默认这 16 个频率**随机定死（不训练）**；★ QT/M3 把它们改成可训练参数。

### 3.2 设备 embedding：设备编号 → 64 维向量

一张可学习的查找表（15 个设备 + padding），Context / Query / MAHV 元信息三处共用。G1 起可切换为**文本语义向量**（冻结 MiniLM + 可学投影），三处共用同一份；语义怎么进模型、在哪些位置起条件化作用，见 §11。

---

## 4. Context 塔（所有变体完全相同）

```
 sensor [B,2149]      value [B,2149,1]     time [B,2149]
    │查表                 │线性投影             │TimeEnc
    ▼                    ▼                   ▼
 [B,2149,64]  +   [B,2149,64]   +   [B,2149,64]     ← 三路直接相加
                        │
                        ▼
              事件向量 x  [B,2149,64]（padding 位置零）
                        │
                        ▼
        ┌──────────────────────────────┐
        │  TimeMixer 骨干               │
        │  · PDM 混合块 × 2             │
        │  · 多尺度下采样 × 3 (÷2 each)  │
        │  · channel independence      │
        └──────────────┬───────────────┘
                       ▼
        H  [B,2149,64]  每条事件的"内容向量"
        c̄  [B,64]       全部有效位置的平均（给 M1 用）
```

已知问题（影响所有变体、行间对比仍公平）：TimeMixer 内部归一化把 padding 也算进统计量；小时/星期相位没对齐真实日历。这是 P0 待修项，也是解释 M2 失败的头号嫌疑。

---

## 5. Query 塔·基础版（MAHV / M1 / M2 用）

```
 query_sensor [B,548]        query_time [B,548]
      │查表                        │TimeEnc（和 Context 同一个模块）
      ▼                           ▼
  [B,548,64]        +        [B,548,64]
                    │
                    ▼
        残差 MLP × 2 + LayerNorm
                    │
                    ▼
          Q  [B,548,64]
```

注意：基础版里 548 个提问**互相不通气**，每个向量独立计算。

---

## 6. 五个变体逐个拆解

每个变体给三样东西：**完整数据流图（标形状）**、**相对基线的改动清单**、**一句话直觉 + 成绩**。

---

### 6.1 MAHV —— 我们的原框架（基线，效果最好）

核心思想：**检索用"元信息"，聚合用"内容"**。
给每个提问现场生成一行对 2149 条历史的聚合权重（所以叫 hypernetwork）。

**① 元信息通道**（不经过 TimeMixer，直接由原始字段构造）：

$$m_\ell=E(d_\ell)+\phi(t_\ell)+W_m v_\ell\in\mathbb{R}^{64},\qquad \ell=1,\dots,L$$

**② 打分**（query 与元信息做内积，缩放点积）：

$$s_{j\ell}=\frac{\langle W_Q q_j,\ W_K m_\ell\rangle}{\sqrt{64}}\in\mathbb{R},\qquad S\in\mathbb{R}^{N\times L}$$

**③ 归一化**（只在有效事件上标准化，**不做 softmax**，权重可正可负）：

$$z_{j\ell}=\frac{s_{j\ell}-\mu_j}{\sigma_j},\qquad \mu_j=\frac{\sum_\ell M_\ell s_{j\ell}}{\sum_\ell M_\ell},\quad \sigma_j^2=\frac{\sum_\ell M_\ell (s_{j\ell}-\mu_j)^2}{\sum_\ell M_\ell}$$

**④ 序列维再混合**（$A$ 零初始化 ⇒ 训练起点 $W\equiv 0$，等价于"先不检索"）：

$$W_{j\cdot}=\lambda\,A\,\mathrm{LN}(z_{j\cdot})\in\mathbb{R}^{L},\qquad A\in\mathbb{R}^{L\times L},\ A^{(0)}=\mathbf{0}$$

**⑤ 用内容加权求和并反标准化**：

$$\hat y_j=\mathrm{denorm}\Big(P\sum_{\ell=1}^{L} W_{j\ell}\,h_\ell\Big),\qquad h_\ell = H_{\ell\cdot}=\mathrm{TimeMixer}(x)_{\ell\cdot}$$

一句话概括：**Key 来自元信息 $m$，Value 来自内容 $H$，权重由 query 现场生成**（故称 hypernetwork）。

| 设计点 | 原始动机 | 事后检验（E2, 2026-08-19） |
|---|---|---|
| Key 用元信息 $m$ | 检索"该看哪些事件"靠布局不靠内容；推测对 padding 污染更鲁棒 | ❌ **动机不成立**：换成内容 Key 仅差 0.0008 |
| 不用 softmax，改 z-score | 权重可正可负，是广义聚合而非凸组合 | ✅ **关键**：换 softmax 掉 0.048 |
| 序列维零初始化线性层 $A$ | 训练从"不检索"平滑起步 | ✅ **关键**：去掉掉 0.044 = 0.027（序列维混合）+ 0.017（零初始化），两个作用均真实 |
| Value 用内容 $H$ | 表达力来自 TimeMixer 内容表征 | 未单独消融 |

**成绩：val nRMSE = 0.6634 ± 0.0074（post-fix，3 seeds）** ✅ 大幅打赢常数 0.8150。
（pre-fix 旧值 0.6828 已作废，见 §7 说明。）

---

### 6.2 M1 Late Fusion —— 所有提问共用一份全局摘要

```
 H [B,2149,64] ──masked 平均池化──► c̄ [B,64]
                                     │ LayerNorm
                                     │ 复制 548 份（广播）
                                     ▼
 Q [B,548,64] ────────► 逐位相加 q + c̄    ← ★ 是"加法"，不是拼接 concat
                                     │
                                     ▼
                          残差 FFN → LayerNorm
                                     │
                                     ▼
                          线性头 → 预测 [B,548,1]
```

| 相对 MAHV 的改动 | 说明 |
|---|---|
| ★ 删掉整个检索机制 | 没有打分、没有权重，2149 条历史压成 1 个向量 |
| ★ 输出路径换成 FFN+线性头 | 不再用 scale-0 投影 |

直觉：不管你问哪个设备、哪个时刻，看到的历史摘要**完全一样**。它是"query 条件化检索到底值多少分"的下界参照。

形式化：$\hat y_j = w^\top\,\mathrm{LN}\big(\mathrm{FFN}(q_j+\mathrm{LN}(\bar c))\big)$，其中 $\bar c=\mathrm{maskedMean}(H)$。

**成绩：pre-fix 0.7949 → post-fix pooled 0.7593 / macro 0.7204 ⚠️**（略赢常数 → 历史有信息，但一个全局向量远远不够；macro 口径下仍输 last-value 0.6926）

> 📎 **定位（导师批注：「M1 做了 pooling，不太行」）**：M1 作为「不做 query 条件化检索」的**下界参照**保留，不再投入。post-fix 后 M1 ≈ M2（0.759 vs 0.764），二者同属「弱检索」水平。正文主线不再展开 M1。

---

### 6.3 M2 标准 Cross-Attention —— 每个提问自己查历史（内容当 Key）

```
 Q [B,548,64] ──LayerNorm──► 作为 Query ─┐
                                         │
 H [B,2149,64] ─LayerNorm─► 作为 Key/Value│   ← ★ Key 是内容 H（MAHV 是元信息 m）
                                         │
                          ┌──────────────▼─────────────┐
                          │ MultiheadAttention (4 头)   │
                          │ score→softmax→加权平均 V     │  ← ★ 用 softmax（MAHV 不用）
                          └──────────────┬─────────────┘
                                         ▼
                                attn_out [B,548,64]
                                         │
 Q ──────────────► 残差相加  q + attn_out   （普通残差，无门控）
                                         │
                                         ▼
                          残差 FFN → LayerNorm → 线性头
                                         ▼
                                 预测 [B,548,1]
```

形式化（单层、仅塔顶）：

$$\tilde q_j=\mathrm{MHA}\big(\mathrm{LN}(q_j),\,\mathrm{LN}(H),\,\mathrm{LN}(H);\,M\big),\qquad \hat y_j=w^\top\,\mathrm{LN}\big(\mathrm{FFN}(q_j+\tilde q_j)\big)$$

与 MAHV 逐项对照（对应 §7.2 的三个因素）：

| 相对 MAHV 的改动 | 说明 | E2 归因 |
|---|---|---|
| ★ Key/Value 都换成内容 $H$ | 元信息通道整个不用了 | +0.0008（无影响） |
| ★ softmax 概率注意力 | 权重被强制为凸组合 $W_{j\ell}\ge0$ | **+0.048** |
| ★ 无序列维 $A$ | 打分归一化后直接聚合 | **+0.044**（保留零初始化门则为 +0.027） |
| ★ 输出路径 FFN+线性头 | 同 M1 | 未单独消融 |
| 细节 | 1 层、只在顶部；out_proj 以 std=1e-3 初始化（初期近似恒等） | — |

补充说明：**cross-attention 不要求两边都是 TimeMixer**。K/V 只需要历史那边给一串向量，Q 是任意向量——Transformer decoder、Perceiver、DETR 都这么用。

**成绩：pre-fix 0.8640 ❌ → post-fix pooled 0.7640 / macro 0.7220 ⚠️**（修复 padding 污染后 pooled 已赢常数 0.8150，但 **macro 仍输给 last-value 的 0.6926**，故只能说"不再是灾难"，不能说"有效方法"；且落后 MAHV 约 0.10。**该差距的来源已由 §7.2 定位到 softmax 与缺少序列维混合，与当初怀疑的 Key 来源无关**。）

---

### 6.4 QT —— 融合层不动（仍是 MAHV），只加强 Query 塔

```
 query_sensor [B,548]     query_time [B,548]
      │查表                    │TimeEnc（★RFF 16 个频率改为可训练）
      ▼                       ▼
  [B,548,64]      +      [B,548,64]
                  │
                  │   ★ 新增①：Δt 分桶 embedding
                  │      Δt = 提问时刻 − 锚点 (0~1800 秒)
                  │      按 log 间隔切 16 桶 → 查表 [B,548,64] → 加上去
                  ▼
        残差 MLP × 2 + LayerNorm
                  │
                  │   ★ 新增②：Query Self-Attention × 1 层
                  │      548 个提问互相看（padding 掩码），
                  │      建模同窗提问的一致性（如多灯联动）
                  ▼
          Q⁺ [B,548,64]
                  │
                  ▼
     ┌───────────────────────────┐
     │  MAHV 融合层（与 6.1 完全相同）│   ← 交互一个字没改
     └─────────────┬─────────────┘
                   ▼
            预测 [B,548,1]
```

| 相对 MAHV 的改动（全在 Query 侧） | 参数增量 |
|---|---|
| ★ RFF 频率 16 个数变成可训练 | +16 |
| ★ Δt 分桶 embedding（16 桶 × 64） | ≈ +1K |
| ★ Query self-attention 1 层 | ≈ +50K |

目的：单独回答「是不是 Query 塔太弱」。

**成绩：0.7007 ✅但不如 MAHV** → Query 塔不是当前瓶颈（还更慢：best epoch 8 vs 2）。

---

### 6.5 M3 —— M2 + 门控残差 + QT 的三样升级（探索性，因素不纯）

```
 Q⁺（QT 的升级版 Query 塔输出）[B,548,64]
      │
      ▼
 Cross-Attention（同 M2）→ attn_out [B,548,64]
      │
      │   ★ 残差改门控：
      │   g = sigmoid( W·[q ; attn_out] )   ∈ (0,1)  [B,548,64]
      │   q' = q + g ⊙ attn_out              ← 门 g 决定放多少进来
      ▼
 残差 FFN → LayerNorm → 线性头 → 预测 [B,548,1]
```

| 相对 M2 的改动 | 相对 MAHV 的改动 |
|---|---|
| ★ 门控残差 | 交互仍是 content CA，不是 MAHV |
| ★ Query 塔三样升级（同 QT） | |

⚠️ 一次改了「交互细节」和「Query 强度」两类因素，**结果不能单独归因**。

**成绩：0.8338 ❌**（输给常数）

---

## 7. 变体对照总表

> ⚠️ **2026-08-16 数值修复（E0）后，全部 pre-fix 数字作废。** 两处 bug：① TimeMixer 归一化的均值/方差把 padding 也算进统计量（样本 80%+ 是 padding）；② 时间特征的小时/星期相位以「各 split 最早事件」为 0 点，未对齐真实日历，导致 train/val 相位错位。修复后重跑，**M2 改善最大（−0.100），从「输常数」变为「赢常数」**——原「标准 CA 在本任务完全无效」的结论不成立。但补测 macro 后 M2 仍输给 last-value（见 §7.1），故它只是「不再是灾难」，谈不上有效。

| | 融合核心 | Key 用什么 | 权重归一化 | Query 塔 | pre-fix pooled | **post-fix pooled** | **post-fix macro** |
|---|---|---|---|---|---|---|---|
| **MAHV** | 生成聚合权重(hypernet) | 元信息 m | z-score+线性层 | 基础 | 0.6828 | **0.6634 ± 0.0074** ✅ | **0.6087** ✅ |
| **E1** | 同 MAHV | 元信息 m | 同上 | ★TimeMixer 骨干 | — | 0.6644 ✅ | 0.6080 ✅ |
| **L1g** | 同 MAHV 但无序列维 $A$ | 元信息 m | z-score+零初始化标量门 | 基础 | — | 0.6906 ✅ | 0.6276 ✅ |
| **QT** | 同 MAHV | 元信息 m | 同上 | ★三件套升级 | 0.7007 | 未重跑 | — |
| **M1** | 全局平均+相加 | —（无检索） | — | 基础 | 0.7949 | 0.7593 ✅ | 0.7204 ⚠️ |
| **M2** | 标准 cross-attn | 内容 H | softmax | 基础 | 0.8640 ❌ | 0.7640 ✅ | 0.7220 ⚠️ |
| **M3** | cross-attn+★门控 | 内容 H | softmax | ★升级 | 0.8338 | 未重跑 | — |
| 常数基线 | — | — | — | — | 0.8150 | 0.8150 | 0.7935 |
| last-value 基线 | — | — | — | — | — | 0.9300 | 0.6926 |

✅ = 两个口径均赢过全部朴素基线；⚠️ = 赢常数但**输给 last-value 的 macro**。macro 由 `src/eval_macro_nrmse.py` 从 checkpoint 补测，各行 pooled 均精确复现 checkpoint 记录值，证明评估管道一致。MAHV 一行的 pooled 为 3 seeds 均值、macro 为 seed2 单次。

训练设置全同：Adam lr=8e-6、≤20 epochs、早停耐心 10、同一份数据。

**显著性口径**：MAHV 3 seeds（1/2/3）= 0.6549 / 0.6669 / 0.6684，**标准差 0.0074**。两个变体差距小于该值一律记「平」。超参检查（等步数 40000，lr 日程 × dropout）MAHV 变化 ≤0.004 → 超参不是瓶颈。

**结论链（post-fix）**：MAHV ≈ E1 > L1g ≫ M1 ≈ M2。

1. MAHV 仍是唯一明显有效的融合原语，领先 M1/M2 约 0.10（pooled）／0.11（macro），两个口径一致；
2. 一份全局摘要不够（M1 0.759）→ 支持"按提问检索"的方向；
3. **Query 塔不是瓶颈，已两次独立验证**：QT 三件套无收益（pre-fix），E1 直接换 TimeMixer 骨干同样打平（0.6644 vs 0.6634±0.0074）；
4. **修完数值后 M1 ≈ M2**（0.759 vs 0.764）：标准 CA 的「按提问检索」相对全局摘要几乎没赚到东西，差距不在 padding，而在检索机制本身（见 §7.2）。
5. 🔴 **M1/M2「赢常数」的说法需降级**：补测 macro 后发现二者（0.720 / 0.722）**输给 last-value 的 0.6926**，且 val/test 一致。它们只赢了最弱的常数基线。**只有 MAHV 家族（含退化的 L1g）在两个口径下同时赢过全部朴素基线**——这反而使 MAHV 的领先更具区分度，但也意味着此前「post-fix 后 M2 已是有效方法」的措辞过强。

---

## 7.1 朴素基线参照线（E0.4，post-fix）

评估用与模型**完全相同**的 mask 与样本集合（val 3,905,496 点 / test 3,422,199 点，与 `MAHV_postfix_seed2` 逐位一致）。

| 方法 | val pooled | val macro | test pooled | test macro |
|---|---|---|---|---|
| train_mean（常数） | 0.8150 | 0.7935 | 0.8337 | 0.7864 |
| context_mean（同设备历史均值） | 0.9751 | 0.8463 | 1.0671 | 0.8619 |
| **last_value（同设备最近一条）** | 0.9300 | **0.6926** | 1.0294 | **0.6774** |
| M1 | 0.7593 | 0.7204 ⚠️ | 0.7841 | 0.7099 ⚠️ |
| M2 | 0.7640 | 0.7220 ⚠️ | 0.7853 | 0.7043 ⚠️ |
| L1g | 0.6906 | 0.6276 | 0.7256 | 0.6401 |
| E1 | 0.6644 | 0.6080 | 0.6959 | 0.6106 |
| **MAHV**（seed2） | **0.6669** | **0.6087** | **0.6965** | **0.6071** |

**两个口径必须同时报**：pooled 按点数加权（高频设备主导），macro 按设备等权。last-value 在两者间**排序反转**——pooled 下 0.930 输给常数 0.815，macro 下 0.693 反而赢常数 0.794（它在低频设备上强、高频设备上差）。只报其中一个都会被质疑挑口径。

**两条结论：**

1. **MAHV 家族在两个口径下都胜出**：MAHV macro 0.6087 领先 last-value 0.084，E1、L1g 同样超过它，val/test 一致。
2. 🔴 **M1/M2 只赢了常数，输给 last-value 的 macro**（0.720 / 0.722 vs 0.693，test 上同向）。因此「post-fix 后标准 CA 已成为有效方法」的说法**过强**——M2 相对最强的朴素基线仍无优势。⚠️ 标记见 §7 主表。

原计划「判据从赢常数升级为赢 last-value」在 pooled 口径下**无需执行**（常数 0.815 仍严于 last-value 0.930），但**macro 口径下必须以 last-value 为准绳**——这正是它筛掉 M1/M2 的地方。

---

## 7.2 机制归因：MAHV 究竟赢在哪一步（E2，post-fix）

导师批注：「MAHV 和 CA 的主要差距，是内积做在 sequence 还是 hidden state」。为回答这个问题，从 MAHV 出发做**单因素拆解阶梯**——每次只拆掉一个部件，其余代码路径逐位相同。

| 变体 | 序列维 $A\in\mathbb{R}^{L\times L}$ | 零初始化 | 分数归一化 | Key 来源 | val nRMSE |
|---|---|---|---|---|---|
| **MAHV（完整）** | 有 | ✓ | masked z-score | 元信息 $m$ | **0.6634 ± 0.0074** |
| **L1g** | **无**（标量门 $\tanh\alpha$） | **✓** | masked z-score | 元信息 $m$ | **0.6906** |
| L1′ | **无** | ✗ | masked z-score | 元信息 $m$ | 0.7076 |
| L2 | 有 | ✓ | **softmax** | 元信息 $m$ | 0.7110 |
| L3 | 有 | ✓ | softmax | **内容 $H$** | 0.7102 |
| （参照）M2 | 无 | — | softmax | 内容 $H$ | 0.7640 |

**单因素效应：**

1. **序列维再混合：+0.027** —— 导师的猜想**成立**。权重不能只是"打分归一化"，还需在历史长度维上再做一次可学习混合。（L1g 0.6906 vs MAHV 0.6634；效应量为 seed 带宽 0.0074 的 3.7 倍）
2. **零初始化冷启动：+0.017** —— L1′ 与 L1g 的唯一差别。零初始化让训练从"先不检索"平滑起步：L1g 首轮 train loss 0.845 与 MAHV 的 0.85 持平，L1′ 则高达 358.9，需 4 个 epoch 才收敛回常数基线水平。
3. **masked z-score → softmax：+0.048** —— 最大的单一因素。z-score 允许 $W_{j\ell}<0$（"这条历史要反着用"），softmax 强制 $W_{j\ell}\ge 0,\ \sum_\ell W_{j\ell}=1$。
4. **元信息 Key → 内容 Key：+0.0008** —— 落在噪声内，**无贡献**。

**关于因素 1 与 2 的分离**：L0→L1′ 的 0.044 原本混杂了「序列维混合」与「零初始化」两个性质。L1g（去掉 $A$、改用零初始化标量门 $\tanh\alpha$，$\alpha^{(0)}=0$）把两者拆开，开训前已验证 step-0 输出与 MAHV **逐位相同**（差 0.0，而 L1′ 差 2.05）。结论：0.044 = 0.027（机制）+ 0.017（稳定性）。**剔除混杂后导师猜想依然成立，但效应量应修正为 0.027。** 附带证据：L1g 学到的门控值 $\tanh\alpha=-0.133$——没有序列维混合时，模型主动把检索权重缩到约 13% 并取负号，佐证"原始 z-score 分数直接当权重"表达力不足。

**关键观察**：三个 softmax/无零初始化的退化变体全部落在 **0.708–0.711** 的窄带内，说明这些机制并非可叠加的增量，而是**破坏任一个即退化到同一「弱检索」水平**。

> 🔴 **claim 撤回**：原 §8 增量点 2「Key 用元信息而非内容，对内容表征质量更鲁棒」**已被本组实验证伪**。该假设成立的前提是内容表征被 padding 污染；E0 修复后内容表征已足够干净（L2 vs L3 仅差 0.0008）。
>
> **替代解释（新主张）**：MAHV 优于 M2 源于三个缺一不可的机制——**(a) 可负权检索**（masked z-score 而非 softmax，+0.048）、**(b) 序列维再混合**（+0.027）与 **(c) 零初始化冷启动**（+0.017）。M2 三者皆无，与 Key 来源无关。

**已登记的局限**：L1′ 与 L1g 在 epoch 20 均仍是最佳且缓慢下降（被 epoch 上限截断，非收敛早停），0.7076 / 0.6906 属上界估计；但 L1′ ep13→ep20 共 8 轮仅降 0.0014，不足以补回差距，结论方向稳健。

---

## 8. 方法定位：与已有 conditioning 工作的关系

本框架可以看作 encoder-decoder + conditioning 的一个实例。

| 我们的变体 | 对应的已有做法 |
|---|---|
| M1 | 全局条件向量（最粗的 conditioning） |
| M2 | Transformer decoder / Perceiver / DETR 的 cross-attention 读取 |
| MAHV | hypernetwork 式 conditioning：按条件现场生成一层聚合权重（同族：HyperNetworks、FiLM/条件 LayerNorm——它们生成通道级缩放偏移，我们生成沿历史长度的聚合权重） |

我们认为的增量点（2026-08-19 修订）：

1. **场景**：条件是「未来的 (设备,时刻) 事件提问」，在**非等间隔事件流**上做检索式解码，这个场景做的人少。（未被证伪，保留）
2. ~~**Key 用元信息而非内容**，对内容表征质量问题（padding 污染）更鲁棒~~ —— 🔴 **已被 E2 证伪并撤回**，见 §7.2。修复 padding 后内容 Key 与元信息 Key 差 0.0008。
3. **【新】检索权重的两个必要机制**：在这个任务上，query 条件化检索要生效，需要 (a) 权重**允许为负**（z-score 而非 softmax），(b) 权重在**序列维再做一次可学习混合**。二者近似等权（各约 0.045），缺一即退化到与「全局摘要」相当的水平。这是用受控单因素消融得到的机制性结论，而非又一个新结构。

与已有工作的关系：FiLM / 条件 LayerNorm 生成**通道级**缩放偏移，我们生成**沿历史长度**的聚合权重；Perceiver IO 的 latent query 读取用 softmax 凸组合，本文结果表明凸组合约束在该任务上有实质代价。

相关工作阅读计划：HyperNetworks、FiLM、ControlNet、Perceiver IO、TFT、mTAN / GRU-D。

---

## 9. 进度与下一步（2026-08-19 更新）

**已完成：**

| 项 | 结论 |
|---|---|
| P0 修数值（padding 进归一化、日历相位） | ✅ 三条基线全部改善，M2 −0.100 从输常数变赢常数；pre-fix 数字全部作废 |
| 全变体补测 macro nRMSE | ✅ 见 §7 主表。**M1/M2 输给 last-value 的 macro**，仅 MAHV 家族两口径全胜 |
| MAHV × 3 seeds | ✅ 0.6634 ± 0.0074，确立显著性口径 |
| 导师建议：TimeMixer 作 Query 塔 | ✅ 0.6644，与 MAHV 打平 → **Query 塔不是瓶颈**（第二次独立验证） |
| 导师建议：MAHV↔M2 单因素分解 | ✅ 见 §7.2，猜想成立但只解释一半；我方原 claim 被证伪 |
| 零初始化门控变体 L1g（分离机制与稳定性） | ✅ 0.6906 → 0.044 = 0.027（序列维混合）+ 0.017（训练稳定性），导师猜想剔除混杂后仍成立 |
| last-value 等朴素参照线（E0.4） | ✅ 见 §7.1，MAHV 在 pooled 与 macro 两个口径下均胜出 |

**待做（按优先级）：**

1. **中层 Cross-Attention（导师建议）**：原动机是「塔顶交互太晚」。但 §7.2 表明差距来自检索机制而非交互位置，且 E1 表明 Query 塔加深无收益——若做，应把 §7.2 的三个机制一并带入中层注入，而不是直接搬标准 CA（否则预期重演 M2）。
2. **文本设备 embedding（导师建议）**：面向跨屋 zero-shot。注意 §7.2 的「Key 来源不重要」只适用于单屋，不影响本项动机。⚠️ 该路径在 serverC 上无测试覆盖（`tests/test_semantic_device_embedding.py` 因仓库根路径推断错误而失败），动手前需先修测试与补齐 `metadata/device_semantics/` 资产。
3. **epoch 上限**：L1′/L1g 均在 ep20 仍最佳，属被截断而非收敛。若要把它们的数字从「上界估计」升级为定论，需放宽到 40 epochs 重跑。
4. **macro 口径补全**：QT / M3 尚未 post-fix 重跑，主表 macro 列留空；MAHV 的 macro 仅 seed2 单次，未建立 macro 的 seed 带宽。
5. 流程纪律：每个实验先在 `EXPERIMENT_LOG.md` 登记假设与唯一配置差异；开训前过 padding 不变性 / 零初始化等价 / 配置生效三项检查（后者因 E2-L1 曾整轮白跑而新增，现由 `model_settings.effective_flags` 落盘自证）。

---

## 10. 附录：形式化定义

**输入与目标。** Context 为事件集 $\mathcal{C}=\{(d_\ell,t_\ell,v_\ell)\}_{\ell=1}^{L}$（$L\le 2149$，右侧 padding 配掩码 $M\in\{0,1\}^L$）；Query 为 $\mathcal{Q}=\{(d_j,t_j)\}_{j=1}^{N}$（$N\le 548$）。目标：预测 $\hat y_j \approx v(d_j,t_j)$。读数按设备 z-score 标准化。

**时间编码。** $\phi(t)=\mathrm{MLP}\big(\big[\tilde\Delta;\ \mathrm{slog}(\Delta);\ \sin/\cos(\tfrac{2\pi t}{86400});\ \sin/\cos(\tfrac{2\pi t}{604800});\ \{\sin(\omega_k\Delta_h),\cos(\omega_k\Delta_h)\}_{k=1}^{16}\big]\big)\in\mathbb{R}^{64}$，其中 $\Delta=t-t_0$，$\Delta_h=\Delta/3600$，$\omega_k\sim\mathcal N(0,0.01^2)$（基线冻结；QT/M3 中可训练）。

**Context 塔。** $x_\ell=E(d_\ell)+W_v v_\ell+\phi(t_\ell)$；$H=\mathrm{TimeMixer}(x_{1:L})\in\mathbb{R}^{L\times 64}$；$\bar c=\mathrm{maskedMean}(H)$。

**Query 塔（基础版）。** $q_j=\mathrm{LN}\big(\mathrm{FFN}^{(2)}\big(E(d_j)+\phi(t_j)\big)\big)\in\mathbb{R}^{64}$。

**M1（late fusion）。**
$$\hat y_j = w^\top\,\mathrm{LN}\big(\mathrm{FFN}(q_j+\mathrm{LN}(\bar c))\big)$$

**M2（标准 cross-attention，单层、仅塔顶）。**
$$\tilde q_j=\mathrm{MHA}\big(\mathrm{LN}(q_j),\,\mathrm{LN}(H),\,\mathrm{LN}(H);\,M\big),\qquad \hat y_j=w^\top\,\mathrm{LN}\big(\mathrm{FFN}(q_j+\tilde q_j)\big)$$

**MAHV（metadata-attention hypernetwork）。** 元信息 $m_\ell=E(d_\ell)+\phi(t_\ell)+W_m v_\ell$（不经过 TimeMixer）；
$$s_{j\ell}=\frac{\langle W_Q q_j,\ W_K m_\ell\rangle}{\sqrt{64}},\qquad z_{j\cdot}=\mathrm{maskedZscore}(s_{j\cdot})$$
$$W_{j\cdot}=\lambda\, A\,\mathrm{LN}(z_{j\cdot})\in\mathbb{R}^{L}\quad(A\in\mathbb{R}^{L\times L}\text{ 零初始化，无 softmax})$$
$$\hat y_j=\mathrm{denorm}\Big(P\sum_{\ell=1}^{L} W_{j\ell}\,h_\ell\Big)$$

**QT。** 交互同 MAHV；query 塔改三处：$\omega_k$ 可训练；$q_j \mathrel{+}= E_\Delta(\mathrm{bucket}_{\log}(t_j-t_0))$（16 桶，上限 1800s）；末端加 1 层 query 间 self-attention。

**M3。** M2 的残差改门控 $g_j=\sigma(W_g[q_j;\tilde q_j])$，$q_j'=q_j+g_j\odot\tilde q_j$；同时启用 QT 的三处升级（双因素，探索性）。

**损失与指标。** $\mathcal{L}=\frac{\sum_j m_j(\hat y_j-y_j)^2}{\sum_j m_j}$；主指标 val pooled nRMSE（z 空间），护栏为 macro nRMSE 与 raw RMSE。

---

## 11. Conditioning：语义信息怎么进模型（2026-09-08 新增，回应导师两次追问）

一句话：**设备语义只有一种注入机制——查出这盏灯的 64 维向量 $E(d)$，加到 token 上；这个 $E(d)$ 在模型里出现在三个位置，所以预测在三处被「这是哪盏灯」条件化。** 没有 FiLM、门控或单独的条件分支。

### 11.1 三个条件化位置

设当前设备向量为 $E(d)$（learned 模式是查表；semantic 模式见 §11.2）。

**位置 1：输入 token（Context 与 Query 两塔）**

$$x_\ell = E(d_\ell) + W_v v_\ell + \phi(t_\ell)\qquad(\text{Context 每条事件})$$
$$q_j^{(0)} = E(d_j) + \phi(t_j)\qquad(\text{Query 每个提问})$$

Context 塔在 TimeMixer 之前把 $E(d_\ell)$ 作为 `sensor_embeddings` 加进每条事件；Query 提问 token 则是「哪盏灯 + 什么时刻」两项之和。换一盏没见过的灯，只是换一个 $E(d)$，其余不动。

**位置 2：中层注入（E3a，主线）**

Query 塔每层 $k$ 先过自己的 TimeMixer block，再用 MAHV（masked z-score 的 cross linear attention，零初始化门控）从 Context 塔的表示 $H$ 读信息加回残差：

$$q^{(k)} = \mathrm{Block}^{q}_k\big(q^{(k-1)}\big) + \mathrm{Inject}\big(q^{(k-1)},\,H\big)$$

这是「预测被历史条件化」的主通道。$q^{(k-1)}$ 里含 $E(d_j)$，所以读历史时已经带着「我是哪盏灯」。

**位置 3：输出头（metadata-attention hypernetwork）**

输出头用 query 向量对每条 context 事件打分，Key 不是 TimeMixer 的内容向量，而是元信息 $m_\ell$——**其中再一次加入 $E(d_\ell)$**：

$$m_\ell = E(d_\ell) + \phi(t_\ell) + W_m v_\ell$$
$$s_{j\ell}=\frac{\langle W_Q q_j,\ W_K m_\ell\rangle}{\sqrt{D}},\qquad W_{j\cdot}=\lambda\,A\,\mathrm{LN}\big(\mathrm{maskedZscore}(s_{j\cdot})\big)$$
$$\hat y_j=\mathrm{denorm}\Big(P\sum_\ell W_{j\ell}\,h_\ell\Big)$$

即输出头是一个由「灯的身份 + 相对时间 + 读数」现场生成聚合权重的小超网络，预测是 context 事件的加权组合。

代码位置：位置 1 `QueryTower`（`device_emb + time_emb`）与 `ContextTower.forward`（`timemixer_input['sensor_embeddings']`）；位置 3 `_metadata_context_repr`。三处都调用同一个 `SharedDeviceEmbedding`。

### 11.2 semantic 模式：$E(d)$ 从哪来

```
 metadata/device_semantics/hh101.yml        每盏灯：房间 + 天花板位置的英文描述
        │ 渲染成 4 段文本
        ▼
 ① device_identity   "Device name: LS003. Device function: light sensor ..."
 ② house_layout      户型与房间相邻关系（全屋共享同一段）
 ③ area_device_roster 各房间有哪些灯（全屋共享同一段）
 ④ current_location  "Current device area: living room. placement: ceiling above the TV wall ..."
        │ 冻结 MiniLM-L6-v2，每段 384 维，归一化后拼接
        ▼
 u(d) ∈ R^1536   （离线算好存 npz，训练时不跑句子模型）
        │ 可学习 Linear(1536→64, 无 bias) + LayerNorm
        ▼
 E_sem(d) ∈ R^64   ← 两塔 + 输出头共用；TimeMixer 自带的 ID 表被关掉
```

$$E_{\mathrm{sem}}(d)=\mathrm{LN}\big(W_s\,u(d)\big),\qquad W_s\in\mathbb{R}^{64\times1536}\ \text{可训},\ u(d)\ \text{冻结}$$

四段里 ②③ 全屋相同，只有 ①④ 区分设备；去掉编号后能区分设备的信息实际只有 ④ 的房间 + 位置短语。这就是 G1 里客厅 LS003 泛化最差的原因（同房间几盏灯文本最接近，MiniLM 向量两两余弦最高 0.98）。

**泛化的机制**：没见过的灯只要写了描述，就能算出 $u(d)$、投影得 $E_{\mathrm{sem}}(d)$，三个条件化位置全部照常工作；learned 模式下新灯没有 ID 行，等于随机向量，所以是下界。

### 11.3 待做变体：布局 token 前置（导师 9/8 建议）

动机：现在房屋级共享信息（户型、房间相邻关系、各房间灯清单）只是被拼进每盏灯的文本里再压成一个向量，模型看不到它作为独立结构；多房屋联合训练时，模型也缺一个「我现在在哪栋房子」的显式信号。

设计：把房屋级信息编成 $K$ 个 **前缀 token**，拼在 context 序列最前面，每条事件仍加自己的 $E(d_\ell)$：

$$\tilde X=\big[\,p_1,\dots,p_K,\ x_1,\dots,x_L\,\big],\qquad p_k=\mathrm{LN}\big(W_p\,u_k^{\mathrm{house}}\big)+e_{\mathrm{prefix}}$$

- $u_k^{\mathrm{house}}$：房屋级文本（如每个房间一段：名称、相邻关系、灯清单）过 MiniLM 的向量，$K$ = 房间数（hh101 为 6），不足补零并 mask；
- $e_{\mathrm{prefix}}$：一个可学的「这是前缀」标记向量；前缀 token 的时间取锚点 $t_0$、读数 0；
- 前缀位置在 `context_mask` 里标为有效，TimeMixer、中层注入、输出头都能读到它；
- 实现：`context_max_len → context_max_len + K`，collate 时插入；关闭该开关时与 E3a 逐位等价；开训前过 padding 不变性检查。

预期：单房屋上收益不大（信息与 ②③ 重复）；多房屋联合训练与 held-out 房屋上应有收益，作为论文表 3 的一行。更便宜的对照：把房屋级向量直接加到每个 token（等价于 house embedding），用于判断「前缀结构」本身是否必要。
