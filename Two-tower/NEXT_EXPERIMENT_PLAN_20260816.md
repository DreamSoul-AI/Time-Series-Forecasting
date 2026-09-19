# 下一步实验计划（2026-08-16）

> **背景**：Stage 1 对比（MAHV 0.6828 / QT 0.7007 / M1 0.7949 / M3 0.8338 / M2 0.8640，常数基线 0.8150）已汇报，导师给出四条核心意见。本文档把导师意见 + 自查 P0 问题转成可执行实验，每个实验统一按「目的与假设 → 改动点 → 配置 → 判读标准 → 成本 → 风险」六项描述。
>
> **对应代码**：`Two-tower/src/casas/dual_tower_model.py`、`src/casas/time_features.py`、`src/model/timemixer.py`
> **协议不变**：HH101 M2M，context 6h（≤2149）→ query 30min（≤548），per-device z-score，MSE，Adam lr=8e-6，≤20 epochs，早停耐心 10，seed=2。所有新实验只允许改文档中列出的因素。

---

## 0. 导师意见 → 实验映射

| 导师批注 | 转化为 | 实验编号 |
| --- | --- | --- |
| M2 的 cross-attention「想做在中间层，不是最后一层」（参考 ViLBERT/LXMERT 与《Smart Home Context–Query Cross-Attention 研究方案》） | 中层单向 CA 注入 | **E3** |
| QT「不要用 MLP，为啥不能直接用 TimeMixer 作为 QT」+「Query 塔太小了」 | TimeMixer 作 Query 塔 | **E1** |
| MAHV vs CA「主要差距是内积做在 sequence 还是 hidden state」 | MAHV→M2 单因素分解阶梯 | **E2** |
| 设备 embedding「以后最好做成 text 的」 | 语义设备表征 pilot | **E4** |
| M1「做了 pooling，不太行」 | M1 降级为附录下界，不再投入 | — |
| 公式放正文对应位置、图改 LaTeX | 报告整改 | **E5** |

**依赖关系**：E0 是一切的前置（修完数值所有基线重跑）；E1 是 E3 的前置（中层注入需要 Query 侧有"层"）；E2、E4 与 E1/E3 相互独立，可并行排队。

---

## 1. 实验总览

| 编号 | 名称 | 回答的问题 | 前置 | 新增 run 数 | 预计周期 |
| --- | --- | --- | --- | --- | --- |
| E0 | 数值修复 + 基线刷新 | 现有结论是否被 padding/日历 bug 污染 | 无 | 5–6 | **主体完成**（8/17 出数：MAHV 0.6669 / M1 0.7593 / M2 0.7640，M2 已赢常数但仍远弱于 MAHV；MAHV seed1/3 排队中，E0.4 last baseline 未做，见 §四·B） |
| E1 | TimeMixer Query 塔 | Query 塔换骨干（非 MLP）有无收益 | E0 | 1 | **完成**：0.6644 vs MAHV 3-seed 0.6634±0.0074，判定「平」→ 换骨干无收益，瓶颈不在 Query 塔 |
| E2 | MAHV↔M2 分解阶梯 | MAHV 赢在哪个因素（Key 来源 / 归一化 / 序列维混合） | E0 | 3+1 | **完成**：序列维 L×L +0.044、z-score vs softmax +0.048、Key 来源 ≈0（原「元信息 Key 更鲁棒」claim 被证伪） |
| E3 | 中层 Cross-Attention | 交互放中间层是否优于塔顶 | E0+E1 | 2 | 第 3 周 |
| E4 | Text 设备 embedding | 语义表征单屋是否掉点、跨屋是否增益 | E0 | 2–3 | 第 3–4 周 |
| E5 | 报告整改 | — | 随时 | 0 | 穿插进行 |

---

## 2. E0：数值修复 + 基线刷新（P0，最高优先）

### E0.1 TimeMixer 归一化跳过 padding

- **目的与假设**：`Normalize` 层把 padding 零值算进均值/方差，序列越短统计量被稀释越严重；假设这是 M2 失败（H 被污染）的头号原因。
- **改动点**：`src/model/timemixer.py` 第 134–150 行 `Normalize.forward`——当前 `mean = x.mean(dim=1)` 不感知 mask。改为接收 `valid_mask [B,L,1]`，用 masked 统计量：

```python
# mask: 1=有效, 0=padding
mean = (x * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
var  = ((x - mean) ** 2 * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
```

  mask 从 `TimeMixerContextBackbone.forward` 的 `sensor_mask`（`dual_tower_model.py` 第 619–625 行已在输入 dict 里）向下传。`denormalize_prediction`（第 647–649 行）用的是缓存的 mean/std，改完统计量后逻辑不变。
- **验收标准（单元测试，跑训练前必过）**：同一样本在尾部追加 500 个 padding 位，有效位置的 `context_hidden` 输出差异 < 1e-5（padding 不变性测试）。测试放 `tests/`。
- **成本**：0.5 天开发 + 测试。
- **风险**：TimeMixer 内部多尺度下采样后 mask 也要同步下采样（÷2 取 stride），漏改会把 bug 换个地方；下采样路径逐一过一遍。

### E0.2 小时/星期相位对齐真实日历

- **目的与假设**：`src/casas/time_features.py` 第 111–117 行直接对 `timestamps` 取 `remainder(86400)` / `remainder(604800)`。若 timestamps 是相对秒则相位完全无意义，若是 epoch 秒则是 UTC 相位 + 星期锚在周四，均与 CASAS 本地日历错位。
- **改动点**：先打印一个 batch 的 `timestamps` 确认语义；然后二选一：① 数据管道直接从 datetime 算 `hour_of_day`、`day_of_week` 传入；② `TimeFeatureConfig` 加 `calendar_epoch_offset_sec` 配置，把本地时区和星期锚对齐。推荐 ①（不留隐式约定）。
- **验收标准**：抽 10 个事件，模型内算出的 hour/weekday 与原始 CSV 里的 datetime 手工核对一致。
- **成本**：0.5 天。
- **风险**：低。注意 DST（CASAS 数据横跨夏令时切换）。

### E0.3 刷新基线：重跑 MAHV / M1 / M2，MAHV 加 3 seeds

- **目的**：修复后所有旧数字作废；MAHV 3 seeds（seed=1/2/3）顺便给出方差，后续对比有显著性参照。
- **改动点**：无（只用修复后代码 + 原配置）。
- **判读标准**：
  - 若 M2 修复后 ≤ 0.75（接近 MAHV）：「padding 污染」假设成立，E3 中层 CA 预期收益可信度上调；
  - 若 M2 仍 > 0.815（输常数）：问题在交互原语本身，E2 分解阶梯权重上调，E3 预期下调。
- **成本**：5 个 run（M1/M2 各 1 + MAHV×3）。
- **风险**：修复可能让 MAHV 本身也变（变好或变坏都正常），对比全部以新数字为准，文档和 `EXPERIMENT_LOG.md` 同步注明「post-fix」。

### E0.4 补 last baseline

- **目的**：7 月记录（`EXPERIMENT_STATUS.md`）表明 same-device last-value 在 hh105 上达 0.7588，比当时所有模型强。现在主表参考线只有常数 0.8150，导师下次必问。
- **改动点**：独立评估脚本；规则固定为「同设备最近一条历史值，无同设备历史时 fallback 到该设备训练集均值」，用与模型**完全相同**的 test mask 和样本集合。
- **验收标准**：n_eval 与模型预测条数完全一致（旧版少了 1.5 万条，不能复现这个错误）。
- **成本**：0.5 天，无训练。
- **风险**：无。若 last < MAHV，主故事需要重新校准，越早知道越好。

---

## 3. E1：TimeMixer 作 Query 塔（回应「不要用 MLP」）

- **目的与假设**：QT 用「Δt 分桶 + self-attention + 可训练 RFF」三个 trick 加强 Query 塔无收益（0.7007 < MAHV 0.6828）。导师建议不堆 trick，直接换骨干。假设：若 Query 塔强度真的不是瓶颈，本实验也应无收益——这本身就是一个干净的结论。
- **改动点**：
  - `dual_tower_model.py` 的 `_resolve_query_tower_mode`（第 170 行）新增 `timemixer` 模式，新建 `QueryTimeMixerTower`：
    - 输入 token：`E(d_j) + φ(t_j)`（无 value 通道），padding mask 用 query mask；
    - 骨干：复用 `PastDecomposableMixingBlock`（第 466 行）× 2，**不做多尺度下采样**（query 是提问集合不是均匀序列，下采样无意义；PDM 的序列维 Linear 依赖固定长度，query 已 padding 到 548，满足）；
    - 归一化必须走 E0.1 修好的 mask-aware 版本。
  - 融合层保持 `query_decoder_mode: metadata_attention_hypernetwork` **一字不动**。
- **配置**：单因素——相对新 MAHV 基线只改 `query_tower_mode: mlp → timemixer`。参数预算控制在 +2M 以内（对照 Context 塔 29M）。
- **判读标准**：对比 post-fix MAHV（3 seeds 均值 ± std）。赢 → Query 塔骨干确是短板，E3 在此之上做；不输不赢 → 仍用它做 E3 载体（为了有"层"）；明显输 → 检查是否过拟合（query 侧容量大但监督弱），减层重试一次即止。
- **成本**：1.5 天开发 + 1 run。
- **风险**：PDM 对非均匀"提问集合"做序列混合在语义上是新用法，可能需要按时间排序 query token（数据管道确认现状即可，不额外做消融）。

---

## 4. E2：MAHV↔M2 分解阶梯（回应「内积做在 sequence 还是 hidden state」）

- **目的与假设**：MAHV 与标准 CA 之间差三个独立因素。导师猜测关键在「权重是否在 sequence 维再加工」。做一个每步只动一个因素的阶梯，把 0.6828 → 0.8640 的差距归因到具体因素。
- **阶梯设计**（L0 → L3 每步一个因素）：

| 步 | Key 来源 | 分数归一化 | L×L 序列维线性 | 检验的因素 |
| --- | --- | --- | --- | --- |
| L0 = MAHV | 元信息 m | masked z-score | 有（零初始化） | 基线（E0.3 已跑） |
| L1 | 元信息 m | masked z-score | **去掉** | sequence 维再混合的价值 ← 导师猜想的直接检验 |
| L2 | 元信息 m | **换 softmax** | 无 | 归一化方式（z-score 可负权 vs softmax 凸组合） |
| L3 | **换内容 H** | softmax | 无 | Key 来源；L3 ≈ 单头版 M2，可与 M2 互为 sanity check |

- **改动点**：`DualTowerConfig` 加三个开关：`mahv_use_seq_mixing: bool`、`mahv_score_norm: zscore|softmax`、`mahv_key_source: metadata|content`，全部在现有 `metadata_attention_hypernetwork` 解码分支内实现（不新建 decoder mode，保证其余代码路径逐位相同）。
- **判读标准**：找到 nRMSE 跳变发生在哪一步。跳变在 L0→L1 → 导师猜想成立，后续设计保留序列维加工；在 L2→L3 → 内容 Key 是毒药，佐证「元信息检索更鲁棒」的论文 claim（§8 增量点 2 直接有了证据）。
- **成本**：1 天开发（三个开关）+ 3 runs。
- **风险**：L3 与 M2 不完全等价（单头 vs 4 头、有无 FFN 细节），结论只用于归因方向，写报告时注明。

---

## 5. E3：中层 Cross-Attention（导师最明确的要求）

- **目的与假设**：导师认为塔顶单次交互太晚，应像 ViLBERT/LXMERT 一样在中间层交换信息。假设：query 中间表示提前读取 context 可以让后续层做条件化加工，优于只在顶部融合。
- **架构约束（先定死，避免跑偏）**：只做**单向**注入——query 流读 context，context 塔不读 query。这样 context 编码仍是 query-independent，`RESEARCH_PLAN.md` 里「一次编码、任意 query 复用」的 dual-tower claim 不被破坏。
- **改动点**：在 E1 的 `QueryTimeMixerTower` 每个 PDM block 之后插入一层 `MultiheadAttention(q=query_hidden, kv=context_repr, key_padding_mask=context_mask)`，残差用**零初始化门控**（`q + tanh(α)·attn_out`，α 初始 0），保证训练起点等价于纯 Query 塔——与 MAHV 的 zero-init 哲学一致，也隔离初始化差异。
- **两个子变体**（先跑 a，有效再跑 b）：
  - **E3a**：每层都读 context **最终层** H（实现最简单，H 只算一次）；
  - **E3b**：第 k 层读 context 第 k 个 PDM block 的中间输出（层对齐，LXMERT 式；需要 `TimeMixerContextBackbone` 暴露中间层 hidden，注意多尺度下采样后长度对齐——只取 scale-0 分支）。
- **配置**：新增 `query_midlayer_cross_attention: true` + `midlayer_ca_source: final|aligned`。塔顶融合保持 MAHV，使本实验相对 E1 仍是单因素（只加中层注入）。
- **判读标准**：E3a vs E1（同 Query 塔、无注入）。赢过 post-fix MAHV → 「中层交互 + 元信息塔顶解码」成为主方法候选，加跑 3 seeds；无收益且 E0.3 中 M2 修复后也没救 → 有证据回复导师「中层 CA 在本任务同样不有效，瓶颈不在交互位置」。
- **成本**：2 天开发 + 2 runs。
- **风险**：中层注入被污染的 context 表示会重演 M2 失败——所以**必须**排在 E0 之后；门控 α 可能学不动（全程≈0），训练后打印各层 α 作为附加诊断。

---

## 6. E4：Text 设备 embedding（回应「以后最好做成 text 的」）

- **目的与假设**：查找表 embedding 无法跨房屋/新设备泛化。text 表征（设备名 + 类型 + 房间位置的自然语言描述 → 冻结句向量模型 → 线性投影到 64 维）在单屋应不掉点，在跨屋 zero-shot 上应有增益。
- **改动点**：复用 `Two-tower-semantic-pilot-20260730` 的现成脚手架（`launch_semantic_pilot.py`、`requirements-semantic-pilot-20260730.txt`），替换 `SharedDeviceEmbedding`（`dual_tower_model.py` 第 281 行）为「冻结 text encoder 输出 + 可训练投影」，Context / Query / MAHV 元信息三处共用同一份，与现状一致。
- **两步走**：
  - **E4a 单屋对齐**：HH101 同协议，唯一变量是 embedding 来源。判读：nRMSE 差距 < 0.01 视为"不掉点"，通过则进入 E4b；掉点 > 0.02 则搁置，向导师汇报"text 表征在单屋有代价，建议放到跨屋阶段再启用"。
  - **E4b 跨屋 zero-shot**：joint hh101–hh104 训练，hh105 零样本测试（leave-one-house-out）。对照组：查找表 + 新屋设备随机初始化。这是 text 方案的真正卖点，赢了就是论文新章节。
- **成本**：1 天接线（pilot 已有大半）+ 2–3 runs。
- **风险**：15 个 LS 设备的文本描述彼此太相似（都是"light sensor in room X"），句向量区分度不足——描述模板里必须带房间/相邻关系信息；先离线看 15 个向量的余弦距离矩阵再开训。

---

## 7. E5：报告整改（穿插进行，不占 GPU）

1. 附录形式化定义拆散，放回各变体小节（导师明确要求）；
2. ASCII 架构图改 LaTeX（导师点名 MAHV 那张）；
3. M1 移入附录，正文主线改为：**基线刷新（E0）→ 机制归因（E2）→ 交互位置（E3）→ 语义表征（E4）**；
4. 主表加 last baseline 列，✅/❌ 判据从"赢常数"升级为"赢 last"；
5. 纪律：每个 run 开跑前在 `EXPERIMENT_LOG.md` 登记假设 + 唯一配置差异，跑完 24h 内补结果。

---

## 8. 决策树与里程碑

```
E0 修复 → 重跑 M2
 ├─ M2 大幅改善（≤0.75）→ padding 假设成立 → E3 按计划推进，预期上调
 └─ M2 仍输常数        → 交互原语本身有问题 → E2 结论优先写入报告，
                          E3 只跑 E3a 一个变体即收敛
E1 TimeMixer-QT vs MAHV
 ├─ 赢  → Query 塔确是短板，E3 在其上做
 └─ 平/输 → 记录"换骨干也无收益"，E1 塔仅作为 E3 载体
E3a vs E1
 ├─ 赢 MAHV → 主方法候选：中层 CA + MAHV 塔顶，加 3 seeds + E3b
 └─ 无收益  → 连同 E0/E2 证据一起回复导师：交互位置不是瓶颈
E4a 单屋不掉点 → E4b 跨屋；掉点则搁置
```

## 9. 时间线

| 周 | GPU 上跑什么 | 并行开发什么 |
| --- | --- | --- |
| 第 1 周 | E0.3 五个 run + E0.4 last | E0.1/E0.2 修复与单测；E1 塔、E2 开关开发 |
| 第 2 周 | E1（1 run）+ E2 阶梯（3 runs） | E3 中层注入开发；E4 文本描述模板 + 向量距离检查 |
| 第 3 周 | E3a/E3b（2 runs）+ E4a | E5 报告整改 |
| 第 4 周 | E4b 跨屋 + 按决策树加跑（3 seeds 等） | 汇总新版报告 |

> 单 run 成本按现有 stage1 设置估计（best epoch 多在 2–8，早停耐心 10）；每周 GPU 排队 4–6 个 run 与第 1 周吞吐一致，时间线可行。

## 10. 快速判断机制（fail-fast，不等全量训练）

目标：坏实验在**分钟级～前 2 个 epoch** 内被识别并砍掉，GPU 时间留给有希望的 run。分三层，成本递增。

### 10.1 层级 0：开训前检查（分钟级，不占训练时间）

| 检查 | 做法 | 不过 = |
| --- | --- | --- |
| padding 不变性 | E0.1 的单元测试（追加 500 个 padding 位，有效位输出差 < 1e-5） | 实现 bug，禁止开训 |
| 零初始化等价 | 带零初始化门控/权重的变体（MAHV、E3 的 α 门），step-0 在同一个 val batch 上的输出必须与其"关掉新组件"的基线**逐位一致** | 接线错误 |
| 首 batch loss 量级 | z-space MSE 初始值应 ≈ 1.0（目标方差）；偏离一个数量级说明标准化/denorm 路径有错 | 数据管道 bug |
| 小批量过拟合 | 固定 64 个样本训 500 步，loss 应能压到 < 0.05；压不下去说明模型没有学习能力（梯度断了/mask 错了） | 实现 bug |

前两项写成 `tests/` 里的 pytest，后两项做成 `--smoke` 模式（train.py 加开关，跑完自动打印判定）。

### 10.2 层级 1：亚 epoch 验证曲线（小时级）

- **现状**：`train.py` 只做每 epoch 一次验证，但 `evaluate()` 已支持 `max_batches` 参数，改动很小。
- **改动**：加配置 `val_check_interval_steps: 1000` + `val_subset_ratio: 0.2`——每 1000 步在**固定**的 20% 验证子集上评一次（子集用固定 seed 采样一次并缓存索引，保证跨 run 可比），追加写入 history CSV。
- **用法**：先把 E0.3 重跑的 MAHV/M1/M2 曲线画成**参照曲线族**（步数 vs val nRMSE，含 3 seeds 的 MAHV 带宽）。之后每个新 run 的曲线实时叠上去看：
  - 前 2000 步就明显在 M2（失败 run）的曲线带里 → 提前警觉；
  - 一直贴着 MAHV 带 → 大概率至少不坏，安心排队。

### 10.3 层级 2：epoch 里程碑 kill 规则

依据现有事实校准：MAHV/M1/M2 及全部超参 sweep 的 best epoch 都在 2，唯一例外是 QT（best epoch 8，带全新可训练组件）。规则：

| 时点 | 条件 | 动作 |
| --- | --- | --- |
| epoch 1 结束 | val nRMSE 比 M1 同期还差 | 黄牌：检查层级 0 是否真的全过 |
| epoch 2 结束 | val nRMSE > 0.815（常数基线） | **红牌 kill**（适用 E1/E2 这类改造现有组件的变体） |
| epoch 4 结束 | val nRMSE > 0.815 | **红牌 kill**（适用 E3/E4 这类带从零学起新组件的变体，参照 QT 收敛慢，放宽窗口） |
| epoch 6 结束 | 未进入 post-fix MAHV ± 0.02 区间 | 停止排队后续同族变体，本 run 跑完留档 |

阈值在 E0.3 出新基线曲线后回填精确数字（本表先按旧数字占位）。

**两条边界（防止误杀）**：

1. kill 规则只用来砍"明显烂"（输常数）的 run，**不要**用早期曲线在两个都还行的变体之间选优——QT 的例子证明早期排名和最终排名可能翻转；
2. lr=8e-6 很小，任何 kill 决定前先看一眼 train loss 是否还在明显下降；还在陡降的给一次延期（+2 epochs），只延一次。

### 10.4 代价与产出

- 开发量：`--smoke` 模式 + 亚 epoch 验证约 0.5 天，一次性投入；
- 收益估算：E2/E3/E4 中每砍掉一个注定失败的 run 省 ~15 个 epoch 的 GPU 时间，且失败原因（实现 bug vs 方法无效）当场分清——这正是 M2 这次踩的坑：跑完了才发现可能是 padding 数值问题而不是方法问题。

---

## 11. 运行纪律（每次开跑前自查）

- [ ] `EXPERIMENT_LOG.md` 已登记：假设、相对基线的**唯一**配置差异、预期判读标准
- [ ] 配置 diff 只含本实验声明的因素（`git diff` 配置文件确认）
- [ ] `screen -ls` 无冲突任务，输出目录不存在旧 `training_summary.json`
- [ ] 层级 0 四项检查全部通过（§10.1，所有新变体）
- [ ] 开跑后 2000 步内看一次亚 epoch 曲线与参照曲线族的相对位置（§10.2）
- [ ] epoch 2 / 4 里程碑到点执行 kill 规则（§10.3），kill 决定记入 `EXPERIMENT_LOG.md`
- [ ] 对比只用 post-fix 数字，旧数字引用时标注 "pre-fix"
