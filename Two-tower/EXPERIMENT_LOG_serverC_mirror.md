# EXPERIMENT_LOG — HH101 M2M Stage 1/2（cross-attention 方案）

> 创建：2026-08-09（服务器 C，B 的完整拷贝）
> 目的：按文档（cross-attention 研究计划）Stage 顺序推进实验；每个 run 一行，导师要求的实验环境信息集中在此。
> 维护：每个 run 结束后补一行结果；代码改动见 git log。

## 一、实验环境（固定设置）

| 项 | 值 |
|---|---|
| 数据 | HH101 CASAS，2012-07-20 ~ 2013-07-25，15 个 LS 光照设备，full precision |
| 切分 | 按时间切分 train/val/test（`/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits`） |
| 样本量 | train 430,369 / val 53,658 / test 52,954 个 anchor 样本 |
| 任务 | M2M event-query：context = 6h 历史窗口（≤2149 events，全设备），query = 未来 30min 全部事件（≤548），uncapped |
| 归一化 | per-device z-score（统计量仅来自训练集） |
| 损失 | MSE（reg only） |
| 优化器 | Adam, lr=8e-6, weight_decay=0.05, StepLR(step=10, gamma=0.1), grad_clip=1.0 |
| 训练预算 | ≤20 epochs, early stop patience=10（对 val pooled RMSE） |
| seed | 2（主表后续需补 3 seeds） |
| 硬件 | RTX 4080 SUPER 32GB（服务器 C），~8.5 min/epoch |
| 参数量 | 基线架构 ~29.6M（绝大部分在 TimeMixer context 塔；交互层/塔头 <0.5M） |

指标口径：
- **pooled nRMSE**（主指标）= 归一化空间所有有效 query 点 pooled RMSE，与 `best_val_rmse` 一致；
- **macro nRMSE**（护栏）= 先每设备 RMSE 再平均；
- **raw RMSE** = 反归一化后 pooled RMSE，与 `test_prediction_metrics.rmse` 一致。

## 二、基线（M0，不训练）

用 `src/run_constant_baselines.py` 计算（2026-08-09 完成，`output/constant_baselines_hh101_m2m_20260809/`）：

| 基线 | 定义 | val pooled | val macro | val raw | test pooled | test macro | test raw |
|---|---|---|---|---|---|---|---|
| train_mean | 恒预测训练集设备均值（z 空间=0） | 0.8150 | 0.7935 | 11.95 | 0.8337 | 0.7864 | 12.42 |
| context_mean | context 窗口内该设备均值 | 0.9751 | 0.8463 | 14.62 | 1.0671 | 0.8619 | 16.16 |
| last_value | context 内该设备最后一个值 | 0.9300 | **0.6926** | 16.19 | 1.0294 | **0.6774** | 17.91 |

结论：
1. **MAHV 基线（val pooled 0.6828）明确优于全部横线基线**（最好 0.8150），上次会议"模型可能跑不赢常数"的担心在主指标上不成立；
2. **但 last_value 的 macro 指标（0.68）与模型相当**——说明在稀设备上模型优势有限，这是导师要的诚实对照，后续每个 run 都要对比这行；
3. val/test 各 ~340-390 万个 query 点，其中仅 1.2-1.6% 的点 fallback（query 设备在 context 中无事件）。

## 三、历史锚点（8 月初，服务器 B，代码 = baseline-serverB-20260809）

| run | best val nRMSE | test raw RMSE | best/total epoch | 备注 |
|---|---|---|---|---|
| MAHV masked_zscore（当前最优基线） | 0.6828 | 10.968 | 2/12 | direct-score + masked-zscore |
| 消融：去 time embedding | 0.6665 | 10.932 | 3/13 | 反而更好——time 特征可疑 |
| 消融：去 device embedding | 0.7569 | 11.978 | 1/11 | device embedding 有用 |
| 消融：全去掉 | 0.7385 | 11.881 | 7/17 | |
| semantic(text) device embedding | 0.7703 | 11.764 | 3/13 | 弱 query 塔下更差 |
| fix time scale (valid_tokens) | 0.6773 | 10.935 | 2/12 | 数值修复，收益小 |
| fix denorm (inverse_affine) | 0.6831 | 10.975 | 2/12 | 无收益 |
| fix both | 0.6775 | 10.934 | 2/12 | |
| shared learned device embedding | 0.6782 | 10.909 | 2/12 | test 最好 |

## 四、Stage 1/2 运行表（2026-08-09 起，服务器 C）

| run | 改动（相对 MAHV 基线） | best val nRMSE | test raw RMSE | epoch | 状态 |
|---|---|---|---|---|---|
| M1_late_fusion | 交互层→context 池化广播（文档 late fusion） | 0.7949 | 12.395 | 7/17 | done 06:11 |
| M2_cross_attention | 交互层→标准单层 Q←C cross-attention | 0.8640 | 12.365 | 7/17 | done 09:28 |
| QT_mahv_upgraded_query | MAHV 不变 + query 塔升级（可训练 RFF + Δt embedding + 1 层 self-attn） | ≤0.7085 | TBD | 8+/20 | running |
| M3_gated_upgraded_query | M2 + 门控残差 + query 塔升级 | TBD | TBD | TBD | queued |

初步解读（2026-08-09 12:15）：
1. **M2 < M1 < MAHV**：弱 query 塔下，vanilla 单层 cross-attention（0.8640）不仅输给 late fusion（0.7949），还输给 train_mean 横线（0.8150）——触发文档 §14 判定规则。同位置对比证明 MAHV 的 metadata-attention hypernetwork 是目前唯一有效的交互原语（0.6828，好 0.18）。
2. M1（0.7949）> train_mean（0.8150）：context 信息有增量价值，但一个全局摘要远不够——支持文档"query-conditioned retrieval"的动机。
3. QT 收敛显著变慢（best epoch 8 vs 基线 epoch 2，单 epoch 1012s vs 505s），当前未超基线，待 early stop 后定论。

判定规则（文档 §14）：若 M2 对 M1 无稳定提升，先查 query 信息量 / context 池化 / 窗口信号 / 缺失编码，再考虑加深。
下一批（视上表结果）：interaction_layers=2/4（方案 B 多层）、relative-time bias（M4）、MAHV+门控/多层混合、3 seeds 复核。

## 四·B、E0 数值修复后重跑（2026-08-16 起，新服务器，vGPU-32GB）

**代码改动（相对 8/09 Stage1 代码，全部行共享）：**
1. E0.1：TimeMixer value 流 Normalize 统计量 + 多尺度 AvgPool 下采样均跳过 padding，归一化后 padding 位置强制清零（`src/model/timemixer.py`，含单测 `tests/test_e0_numeric_fixes.py`，padding 垃圾值不变性通过）；
2. E0.2：时间原点改为首事件所在周的周一 00:00（`src/casas/dataset.py`），hour/weekday 相位对齐真实日历且跨 split 一致（旧实现各 split 相位互不一致，是真实的 train/val 分布错位）。

**假设**：E0.1 主要利好依赖 context_hidden 内容的行（M2 最受益）；E0.2 利好所有用 hour/weekday 特征的行。MAHV 依赖元信息检索，预期受影响较小。

**环境差异声明**：新机器为 vGPU-32GB（原服务器 C 为 RTX 4080 SUPER）；hh101 full-precision splits 由原始 LS 数据按同规则重建（80/10/10 按事件数切，重建流程在 hh105 上逐行复现原文件验证通过；test anchors=52,954 与原环境一致）。timemixer.py 以 semantic-pilot 版为基底重建（denorm_mode/use_device_embedding 按测试规格补齐，91 项测试通过）——如与服务器 C 原文件有出入，以测试套件为准。

| run | 配置 | 唯一差异 | best val nRMSE | test raw RMSE | epoch | 状态 |
|---|---|---|---|---|---|---|
| MAHV_postfix_seed2 | hh101_m2m_mahv_masked_zscore | E0 修复 | **0.6669** | 10.86 | 12/20 | done 10:13 |
| M2_postfix_seed2 | hh101_m2m_stage1_M2_cross_attention | E0 修复 | **0.7640** | 11.75 | 17/20 | done 13:59 |
| M1_postfix_seed2 | hh101_m2m_stage1_M1_late_fusion | E0 修复 | **0.7593** | 11.88 | 7/17 | done 16:22 |

对照（pre-fix → post-fix）：

| 模型 | 旧 val nRMSE | 新 val nRMSE | Δ | 旧结论 | 新结论 |
|---|---|---|---|---|---|
| MAHV | 0.6828 | 0.6669 | −0.016 | 最优 | 仍最优 |
| M1 | 0.7949 | 0.7593 | −0.036 | 略赢常数 | 仍赢常数，且接近 M2 |
| M2 | 0.8640 | 0.7640 | −0.100 | 输常数 0.8150 | **已赢常数** |
| 常数 | 0.8150 | 0.8150 | — | — | — |

解读（2026-08-17）：
1. 三条线都变好，E0 修复有效；M2 改善最大（−0.10），「padding 污染导致 M2 失败」部分成立。
2. M2 新成绩 0.7640 打赢常数 0.8150，但远未到 ≤0.75 的强通过线，也仍明显弱于 MAHV（差 0.097）。
3. 新排序：MAHV ≫ M1 ≈ M2 > 常数。M1/M2 几乎打平（0.759 vs 0.764），说明修好数值后「按提问检索」相对全局摘要的优势变小，但 MAHV 的元信息检索仍是唯一大幅有效的融合原语。
4. 按决策树：E2 分解阶梯仍优先（定位 MAHV 赢在哪一步）；E3 中层 CA 可以试，但预期下调——塔顶标准 CA 修好后仍打不赢 MAHV。

判读标准（跑前登记）：
- M2 修复后 ≤0.75 → "padding 污染解释 M2 失败"成立，中层 CA（E3）预期上调；
- M2 仍 >0.815 → 问题在交互原语本身，机制分解阶梯（E2）优先；
- MAHV 修复后数字为后续所有实验的新基线，旧 0.6828 标注 pre-fix。

输出：`output/exp_hh101_m2m_stage1_postfix_20260816/`；日志：`/root/autodl-tmp/training_logs/stage1_postfix_20260816/`。

## 四·C、E1：TimeMixer Query 塔 + E0.3 补 seeds（2026-08-17 起，串行链）

**假设（跑前登记）**：QT 三 trick 加强 Query 塔无收益的结论若稳健，换骨干（PDM 块替换残差 MLP）也应无收益；若有收益，说明短板在骨干而非 trick，E3 在此塔上做。

**E1 唯一配置差异**：相对 MAHV_postfix_seed2，仅 `query_tower_mode: mlp → timemixer`（配置 `hh101_e1_query_timemixer.yml`）。融合层保持 metadata_attention_hypernetwork 不变。Query 塔实现：`PastDecomposableMixingBlock × 2`（mask-aware 下采样 + 输出清零），输入仍为 E(d)+φ(t)，参数 ~52K（原 MLP ~33K，远小于 +2M 预算）。

> **更正（2026-08-21）**：上行参数量为当时手工估算，不准。按 E1 配置实例化实测：MLP 版 Query 塔自有参数 17,024，TimeMixer 版 66,688（每个 `PastDecomposableMixingBlock` 恰含 8 个 Linear(64,64) = 33,280）。量级判断（远小于 +2M 预算）与所有判读不受影响。另注：Query 侧 PDM 块只含通道维 64×64 混合；Context 塔 `timemixer_full` 的 ~27.4M 来自其 PDM 块内随 seq_len 平方增长的 L×L 混合层（实测 trend 18.2M + season 9.1M，最大矩阵 2149×2149），两者不是同一实现。

**跑前检查（§10.1 层级 0）**：91 项单测通过；前向冒烟通过（输出形状 [B,N,1]；篡改 padding 位置的 query 输入，有效位输出逐位不变，diff=0.0）。

**判读标准**：对比 MAHV 3 seeds（seed1/2/3，本链后两个 run 补齐）均值 ± std。赢出带宽 → Query 骨干确是短板；平 → 仅作 E3 载体；明显输 → 减层重试一次即止。kill 规则：epoch 2 结束 val nRMSE > 0.815 即砍。

| run | 配置 | 唯一差异 | best val nRMSE | epoch | 状态 |
|---|---|---|---|---|---|
| E1_queryTM_seed2 | hh101_e1_query_timemixer | query_tower_mode=timemixer | **0.6644** | 12/20 | done 8/17 23:42 |
| MAHV_postfix_seed1 | hh101_m2m_mahv_masked_zscore_seed1 | seed=1 | **0.6549** | 5/15 | done 8/18 10:06 |
| MAHV_postfix_seed3 | hh101_m2m_mahv_masked_zscore_seed3 | seed=3 | **0.6684** | 14/20 | done 8/18 15:12 |

MAHV 3 seeds：0.6549 / 0.6669 / 0.6684，均值 **0.6634 ± 0.0074**。E1 0.6644 落在均值上（+0.001），判读：**换 TimeMixer Query 骨干无收益**，仅作 E3 载体。

**E1 最终判读（8/18 seeds 齐全后）**：E1 = 0.6644，MAHV 3-seed = 0.6634 ± 0.0074，差 +0.001，**落在带宽正中，判定「平」**。结论：**把 Query 塔骨干从残差 MLP 换成 TimeMixer 风格 PDM 块无收益**，与 QT（三 trick 加强 Query 塔）的无收益结论互相印证——**瓶颈不在 Query 塔容量或骨干形式**。E1 塔按计划仅作为 E3 中层注入的载体（需要「有层」的 Query 塔）。

**事故记录（8/17 晚）**：E1 训完后系统盘写满（30G，逐点预测 CSV 单 run 约 600MB 是主因），后续 5 个 run 秒失败。已清盘（含误删 `moved_from_system_20260706` 旧实验归档——该目录是 `Two-tower/output` 软链接目标，6–7 月旧 run 的 checkpoint/预测文件不可恢复，文字记录仍在各 EXPERIMENT_STATUS/LOG）。8/18 起训练脚本支持 `SKIP_PRED_ARTIFACTS=1` 跳过逐点 CSV 导出，续跑链 `run_resume_chain_20260818.sh` 启用该开关。

输出：`output/exp_e1_and_seeds_20260817/`；日志：`/root/autodl-tmp/training_logs/e1_and_seeds_20260817/`、`/root/autodl-tmp/training_logs/resume_chain_20260818/`。

## 四·D、E2：MAHV↔M2 分解阶梯（2026-08-17 登记，排在 E1 链之后自动开跑）

**假设（跑前登记）**：MAHV(0.667) 与 M2(0.764) 的差距由三个因素构成，阶梯逐步从 MAHV 走向 M2，找 nRMSE 跳变发生在哪一步。跳变在 L0→L1 → 导师「内积在 sequence 维再加工」猜想成立；在 L2→L3 → 内容 Key 是主因，直接佐证「元信息检索更鲁棒」的论文 claim。

**实现**：新增开关 `metadata_attn_use_seq_mixing`（False 时权重直接用归一化分数，不过 L×L 零初始化线性层）；Key 来源与归一化方式复用已有开关 `attention_key_source` / `metadata_attn_score_transform`。全部在 metadata_attention_hypernetwork 分支内实现，其余代码路径逐位相同。91 项测试通过；四个变体（含 L0）前向/反向冒烟通过。

| 步 | run | 相对上一步唯一差异 | best val nRMSE | 状态 |
|---|---|---|---|---|
| L0 | = MAHV_postfix_seed2 | —（基线） | 0.6669 | done |
| L1 | E2_L1_seed2 | 意图：去掉 L×L；**实际未生效**（`train.py` 未把 `metadata_attn_use_seq_mixing` 传入 DualTowerConfig，默认仍为 True） | 0.6669 | done 但作废：与 L0 逐 epoch 曲线完全相同 |
| L2 | E2_L2_seed2 | masked z-score → softmax（L×L 仍在） | **0.7110** | done 8/19 00:31 |
| L3 | E2_L3_seed2 | 元信息 Key → 内容 H（softmax + L×L 仍在） | **0.7102** | done 8/19 05:00 |

有效结论：跳变在 **z-score → softmax**（0.667 → 0.711，+0.044），不在 Key 来源（L2≈L3）。L2/L3 仍远好于 M1/M2（0.76），也仍赢常数 0.815。

**接线 bug 与修复（2026-08-19）**：`create_model` 未把 `metadata_attn_use_seq_mixing` 传入 `DualTowerConfig`，导致 L1/L2/L3 三个 run 的 L×L 层实际都还在。已修：① `train.py` 补传该字段；② 新增 `effective_model_flags(model)`，把模型实例上**真正生效**的开关写进落盘 `model_settings.effective_flags`，配置未传达时事后可立即发现；③ 端到端验证 YAML→模型：L1 的 `metadata_hyper_linear_present=False`、基线仍为 True，91 项测试通过。

注：L2/L3 的既有数字含 L×L 层，作为「softmax + 序列维线性」的组合点仍有效，但不是纯净的单因素步骤；L1 重跑后需按新拓扑重述阶梯。

| 补跑 | run | 唯一差异 | best val nRMSE | epoch | 状态 |
|---|---|---|---|---|---|
| L1' | E2_L1_seed2_rerun | 相对 L0 仅去掉 L×L（`effective_flags.metadata_hyper_linear_present=false` 自证生效） | **0.7076** | 20/20 | done 8/19 04:45 |

**判读（跑前登记）**：对照 MAHV 3-seed 带宽 0.6634 ± 0.0074。① L1' ≈ 0.667（落在带宽内）→ 序列维再加工无贡献；② L1' ≈ 0.71（跳到 L2 水平）→ 序列维线性才是主因。

**结果：命中假设②。** L1' = 0.7076，比 MAHV 均值差 0.044（≈6σ），远在带宽外。**导师「内积要在 sequence 维再加工」的猜想成立。**

### E2 最终归因表（修正拓扑后）

| 变体 | 序列维 L×L | 分数归一化 | Key 来源 | val nRMSE |
|---|---|---|---|---|
| MAHV（L0） | 有 | masked z-score | 元信息 | **0.6634 ± 0.0074**（3 seeds） |
| L1' | **无** | masked z-score | 元信息 | 0.7076 |
| L2 | 有 | **softmax** | 元信息 | 0.7110 |
| L3 | 有 | softmax | **内容 H** | 0.7102 |

单因素效应：

1. **序列维 L×L 线性：+0.044**（L0 → L1'）
2. **masked z-score → softmax：+0.048**（L0 → L2）
3. **元信息 Key → 内容 Key：+0.0008**（L2 → L3，噪声内）

**三条结论：**

1. **两个机制近似等权重且缺一不可。** L1'/L2/L3 三点全部挤在 0.708–0.711 的窄带内，说明不是可叠加的增量，而是破坏任一机制即退化到同一「弱检索」水平。
2. **Key 来源不重要——原 claim 被证伪。** 报告 §8 增量点 2「Key 用元信息而非内容，对内容表征质量更鲁棒」需**撤下或大幅弱化**：E0 修复 padding 后内容表征已足够干净，L2 vs L3 差 0.0008。原假设「M2 失败是因为内容 Key 被污染」在修复后不再成立。
3. **MAHV 优于 M2（0.663 vs 0.764）的机制解释改写为**：不是 Key 用了元信息，而是 (a) masked z-score 允许**负权检索**（softmax 强制凸组合）+ (b) 权重在**序列维再做一次可学习混合**。M2 两者皆无。

**局限（写报告须注明）：**

- L1' 在 epoch 20 仍是最佳且缓慢下降，是被 epoch 上限截断而非收敛早停，0.7076 属上界估计；但 ep13→ep20 共 8 轮仅降 0.0014，不足以补回 0.044，结论方向稳健。
- ~~L0→L1' 同时移除了「序列维混合」与「零初始化冷启动」两个性质~~ → **已由 L1g 分离，见下**。

### E2 补充：L1g 零初始化门控（2026-08-20）

**目的**：L1' 同时丢了「序列维混合」和「零初始化冷启动」，无法区分 0.044 里哪部分是机制、哪部分只是训练稳定性。L1g 保留零初始化性质但仍无序列维混合：权重 $= \tanh(\alpha)\cdot\lambda\,\mathrm{LN}(z)$，$\alpha^{(0)}=0$。

**层级 0 检查（开训前）**：step-0 输出与 MAHV **逐位相同**（差 0.0），与 L1' 差 2.05；门控参数梯度非零；`effective_flags` 落盘自证 `zero_init_gate=true, hyper_linear_present=false`。

| run | 序列维 | 零初始化 | best val nRMSE | epoch | ep1 train loss |
|---|---|---|---|---|---|
| MAHV（L0） | L×L 线性 | ✓ | **0.6634 ± 0.0074** | — | 0.85 |
| **L1g** | **无**（标量门） | **✓** | **0.6906** | 20/20 | 0.845 |
| L1' | 无 | ✗ | 0.7076 | 20/20 | **358.9** |

**结论：0.044 的差距一分为二。**

- **训练稳定性贡献 0.017**（L1' 0.7076 → L1g 0.6906）：零初始化让训练从「不检索」平滑起步，L1g 首轮 train loss 0.845 与 MAHV 的 0.85 持平，L1' 则达 358.9。
- **序列维混合本身贡献 0.027**（L1g 0.6906 → L0 0.6634，仍为 seed 带宽的 3.7 倍）：即使补上零初始化，去掉 L×L 仍显著变差。**导师猜想在剔除混杂因素后依然成立**，但效应量应从 0.044 修正为 **0.027**。
- 学到的门控 $\tanh(\alpha)=-0.133$：模型主动把权重缩到约 13% 并取负号，说明无序列维混合时最优策略是弱化检索——佐证「原始 z-score 分数直接当权重」表达力不足。
- 局限同 L1'：L1g 亦在 ep20 仍最佳（被上限截断），0.6906 属上界估计。

## 四·E、E0.4 last-value 等朴素基线（2026-08-20，post-fix 数据管道）

**验收（关键）**：评估点数与模型**完全一致**——val 3,905,496 / test 3,422,199，与 `MAHV_postfix_seed2` 的 `val/test_prediction_metrics.num_points` 逐位相同。7 月「少 1.5 万条」的错误未重现。脚本 `src/run_constant_baselines.py`，与模型共用同一 data_module、同一 `mask_reg`。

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

macro 由 `src/eval_macro_nrmse.py` 从各 checkpoint 补测（新增脚本，约 2 分钟/个，无需重训）。**每一行的 pooled 均精确复现该 checkpoint 记录的 val_rmse**（M1 0.759317、M2 0.763989、E1 0.664421、L1g 0.690643、MAHV 0.666933），证明评估管道与训练完全一致。

**结论一：MAHV 家族在两个口径下都胜出。** MAHV macro 0.6087 领先 last-value 0.084；E1（0.6080）、L1g（0.6276）同样超过它，val/test 一致。

**结论二（新，需修正报告措辞）：M1/M2 输给 last-value 的 macro。** 二者 macro 0.7204 / 0.7220 均差于 last-value 的 0.6926，test 上同向（0.7099 / 0.7043 vs 0.6774）。它们只赢了最弱的常数基线。因此此前「post-fix 后 M2 从输常数变赢常数、标准 CA 已是有效方法」的说法**过强**，应降级为「不再是灾难，但相对最强朴素基线仍无优势」。**只有 MAHV 家族（含退化的 L1g）在两个口径下同时赢过全部朴素基线**——这反而让 MAHV 的领先更具区分度。

**结论三：判据只需在 macro 口径下升级。** pooled 下 last_value = 0.9300 反而输给常数 0.8150（pooled 按点数加权、高频设备主导，last-value 在高频设备上差），常数仍是更严格的线；但 macro 下 last_value 0.6926 优于常数 0.7935，是真正的准绳——正是它筛掉了 M1/M2。**主表两列必须同时给**：只报 pooled 会被质疑挑口径，只报 macro 会低估 last-value 与常数的差距。

输出：`output/constant_baselines_hh101_m2m_postfix.json`、`output/mahv_postfix_seed2_macro_nrmse.json`。

新增脚本 `src/eval_macro_nrmse.py`：从任意 checkpoint 补测 per-device macro nRMSE，约 2 分钟/个，无需重训。注意它必须复刻 `train.py` 里「用 `sensor_vocab` 覆盖 `num_sensors`」这一步，否则 device_embedding 形状与 checkpoint 对不上。

---

## 四·F、E4 闸门检查：文本设备表征区分度（2026-08-20，0 GPU）

**动机**：E4 计划书已登记风险「15–18 个 LS 设备的文本描述彼此太相似，句向量区分度不足」，并要求「先离线看向量的余弦距离矩阵再开训」。本次执行该闸门。

**做法**：`src/e4_gate_text_separability.py`，用 hh105 现成的 `device_registry.json`（18 个 LS 设备）+ 本地缓存的 `all-MiniLM-L6-v2`，复刻 `render_device_sections` 的四段式模板，比较三种渲染方式。hh101 无 registry（仅有平面图 PNG），但风险性质相同，故用 hh105 代跑。

**结果：闸门未通过。**

| 渲染方式 | 同房间对中位相似度 | 判定 |
|---|---|---|
| A. 四段拼接（现行 `render_device_texts`） | 0.9550 | ✅ |
| B. 仅区分性字段 | 0.9571 | ✅ |
| **C. 去掉设备编号** | **1.0000** | ❌ |

**致命项**：去掉设备编号后，**14/18 个设备落入 3 组完全相同的文本**（余弦精确 = 1.0000）——
- bedroom ×6：LS006/008/010/012/013/016
- living room ×5：LS003/005/014/015/017
- kitchen ×3：LS004/007/019

原因是 registry 里所有 LS 设备的 `function` 全是 `light`、`function_detail` 全是 `unknown`，房间只有 7 种。**唯一区分它们的信息是设备编号字符串**（"LS010" vs "LS012"），而编号无语义、不可跨屋迁移（hh105 的 LS007 与 hh101 的 LS007 毫无关系）。

**结论与行动**：

1. **E4b 跨屋 zero-shot 在当前元数据下不成立**，先补数据再谈模型。必须在模板中加入房间内位置、相邻关系、朝向等可区分且可迁移的信息。hh105 已有 `hh105_floorplan_audit.yaml` 与 `hh105_semantic_neighbors.json` 可作来源；hh101 只有平面图 PNG，需要人工标注。
2. **E4a 单屋对齐仍可跑但意义有限**：单屋内模型可以靠编号字符串区分设备，大概率「不掉点」，却证明不了任何关于语义迁移的事——属于会给出误导性绿灯的实验。
3. ⚠️ **方法论提醒**：全局中位相似度（0.90–0.95）看起来完全正常，是因为被 125 个跨房间对拉低；问题全部集中在 28 个同房间对上。**判据必须用同房间对，不能用全局统计量**——脚本初版就踩了这个坑。

**成本**：约 40 分钟，0 GPU。**这正是闸门检查的价值——避免了先花 1 天接线 + 2–3 个 run 才发现数据不支持。**

---

## 四·G、E3a 中层检索注入（2026-08-20 完成）

> 开训前登记见下。导师批注：「cross-attention 想做在中间层，不是最后一层」。

**结果（ep6 最佳，ep16 早停）**

| | val pooled | val macro | test pooled | test macro |
|---|---|---|---|---|
| E1（对照，同 Query 塔、无注入） | 0.6644 | 0.6080 | 0.6959 | 0.6106 |
| **E3a** | **0.6498** | **0.5886** | **0.6883** | **0.6048** |
| MAHV（seed2） | 0.6669 | 0.6087 | 0.6965 | 0.6071 |

- 相对 E1：val pooled **−0.0146**（约 2 倍 seed 带宽 0.0074），val macro −0.0194。预先预测「无显著收益」**被证伪**。
- `effective_flags.query_midlayer_injection_layers = 2`，开关确实生效；pooled 精确复现 checkpoint 0.649762。
- 训练动力学与 MAHV 不同：ep6 见底后 train/val 同步变差（train loss 0.571→0.603），不是单纯过拟合验证集。
- **尚未归因给「交互位置」**：注入模块 +27% 参数（43.6M vs 34.3M）。要赢，需补等容量对照；当前只能说「加上中层 MAHV 原语注入后数字更好」。

**唯一配置差异**（相对 E1，`query_midlayer_injection: false → true`）：在 TimeMixer Query 塔的每个 PDM block 之后插一层中层检索注入，读 context 最终层 $H$。塔顶融合仍是 MAHV，一字未改。

**关键设计决定：注入用 MAHV 原语，而非原计划的标准 softmax MHA。**

原计划（`NEXT_EXPERIMENT_PLAN_20260816.md` §5）写的是插 `nn.MultiheadAttention` + 零初始化门控。但 §7.2 的归因表明 softmax 是最大的单一损失（+0.048）、无序列维混合再损 0.027——照原计划做等于**把 M2 的原语搬到中间层**，「交互位置」与「检索原语」两个因素混在一起，跑出空结果无法归因。改为：

$$z_{j\ell}=\mathrm{maskedZscore}\Big(\tfrac{\langle W_Q q_j,\,W_K h_\ell\rangle}{\sqrt{d}}\Big),\qquad
W_{j\cdot}=\lambda A\,\mathrm{LN}(z_{j\cdot}),\qquad
q_j \leftarrow q_j + P\!\sum_\ell W_{j\ell} h_\ell$$

保留三机制中的可负权检索与序列维再混合；$A$ 零初始化。Key/Value 均取 $H$（§7.2 已证 Key 来源差 0.0008，用内容可让模块自包含）。这样相对 E1 的唯一变量确定为**交互位置**。

**踩到并避开的坑：零初始化死锁。** 原计划的「零初始化门控」叠加 MAHV 的「零初始化 $A$」会使两者梯度互相归零——$\partial L/\partial A \propto \tanh(g)=0$ 且 $\partial L/\partial g \propto P(WH)=0$——模块永久静默，会跑出一个假的空结果。故只保留 $A$ 零初始化，不加门控；此时输出对 $A$ 线性，step-0 等价成立且梯度非零。实现时一度把 `out_proj` 也零初始化，同样构成死锁，已由测试捕获。

**开训前三项检查**（`tests/test_e3_midlayer_injection.py`，5 项全过）：

1. **零初始化等价**：把 E1 权重拷入后，step-0 输出与关闭注入**逐位相同**（atol=0）。
2. **梯度非零**：`seq_mixing` 与 `out_proj` 均收到非零梯度（专门防死锁）。
3. **padding 不变性**：污染 context padding 位不影响预测。

**配置生效自证**：`effective_flags` 记录 `query_midlayer_injection_layers: 2`。

**⚠️ 已登记的混杂因素**：注入模块含 2 个 $L\times L$ 矩阵，参数量 43.58M vs E1 的 34.3M（**+27%**）。若 E3a 赢，需补一个等参数量对照才能归因给位置；若 E3a 平或输，**加了容量仍无收益**反而使负面结论更强。

**预先预测（开跑时登记）已被证伪**：当时根据 §7.2 预测「交互位置不是瓶颈、无显著收益」。实际相对 E1 改善 0.0146，超出 seed 带宽。下一步若要归因给位置本身，需等容量对照。

---

## 四·H、F1o Query 塔加性输出读出（2026-08-25 开训前登记）

> 导师架构图是 `Context TimeMixer ↕ Cross Linear Attention ↕ Query TimeMixer → Prediction`，预测从 **query 塔**出来。

**要补的算法缺口**：现状 `prediction = context_tower.scale0_projection(decoded_hidden)`，而 `scale0_projection` 直接返回 `self.timemixer.projection_layer`——**输出头是借用 context 塔的**。`query_vec` 只经由 `metadata_q_proj` 生成注意力权重，**从不加性进入预测**。这与导师图不一致。

**唯一配置差异**（相对 E3a）：`query_output_tower: context → query_additive`。

$$\hat y_j=\mathrm{denorm}\Big(P_{\mathrm{ctx}}\big(\textstyle\sum_\ell W_{j\ell}h_\ell\big)+P_{\mathrm{qry}}(q_j)\Big)$$

$P_{\mathrm{qry}}$ 末层零初始化，step-0 与 E3a 逐位相同。参数 +65（`d_model=64` 的 linear 头），实测 250827 → 250892。

**为什么是加性而非替换**：替换会把检索读出整个拿掉，而 $\sum_\ell W_{j\ell}h_\ell$ 正是 MAHV 0.6634 的来源，风险不可控。加性零初始化让本实验单独回答一个问题：**`query_vec` 里是否存在注意力权重通道表达不了的信息**。

**预登记判读**：对照 E3a val pooled 0.6498，MAHV 3-seed 带宽 ±0.0074。

- < 0.6424：有效，query 表征含权重通道表达不了的可加信息，支持把读出移到 query 侧；
- 落在 0.6424–0.6572：判「平」，结论是 query 表征无额外可加信息——注意力权重通道已充分利用 query 侧信息。这是可写进论文的负结果，也说明导师图里 `→ Prediction` 的位置在本任务上不是瓶颈；
- > 0.6572：新增自由度有害，需检查是否与 denorm 尺度耦合。

**开训前检查**（`tests/test_f1o_query_output_head.py`，10 项全过）：

1. **零初始化等价**：拷入 E3a 权重后 step-0 逐位相同（atol=0），linear/mlp 两种头都测；
2. **默认不构造**：默认配置 `query_tower_output_head is None`，保证 E3a 及历史路径完全不变；
3. **梯度非零**：末层置零后仍有梯度（MLP 头只置零末层，隐藏层保持非零，防 E3a 踩过的死锁）；
4. **padding 不变性**：污染 query padding 位的设备 ID 不影响有效位；且 F1o 不放大既有泄漏。

**配置生效自证**：`effective_flags` 新增 `query_output_tower` 与 `query_tower_output_head_present`；已核对 E3a 配置报 `context/False`、F1o 配置报 `query_additive/True`。

**⚠️ 写检查时发现的既有缺陷（E0.3 候选，本次不修）**

QueryTower 的 `time_encoder` **不是完全掩码感知的**：即便传入 `key_padding_mask`，污染 query padding 位的时间戳仍会改变**有效位**的时间编码（实测 0.466）。已定位：设备 embedding 与 PDM 序列混合都干净（污染设备 ID → 0.0），泄漏全部来自 time_encoder。

- 与 F1o 无关：`query_output_tower='context'`（即 E3a）泄漏 4.4e-2，比 F1o 的 2.0e-2 **更大**；
- 属 E0.1/E0.2 同一类缺陷，影响 MAHV / E1 / E3a / L1g **全部**已报告数字；
- 实际严重性有限但非零：collate 把 padding 的 `query_time` 填成常数 0.0（`dataset.py` 的 `pad_sequence`），所以污染是确定性的，但**污染量随样本的 padding 槽位数量变化**，即有效 query 数不同的样本得到不同偏移的时间编码；
- **本次决定不修**：修了会改变 E3a 数字、破坏 F1o/F1 与 E3a 的可比性。已由 `test_documents_preexisting_time_encoder_padding_leak` 固定该事实，修好后测试会失败以提示同步更新本日志；
- 另一个易踩的坑：`metadata_hyper_linear`（L×L）零初始化，新建模型的 MAHV 检索**恒为 0**，不先扰动它做任何不变性检查都会假通过。测试里的 `_activate()` 专门处理这点。

**结果（2026-08-26 完成，早停 ep17，best ep7）**

| | val pooled | val macro | test pooled | test macro |
|---|---|---|---|---|
| E3a | 0.6498 | 0.5886 | 0.6883 | 0.6048 |
| F1o | **0.6434** | **0.5814** | 0.6842 | 0.5970 |

**判读：平。** Δ −0.0064 落在 ±0.0074 带宽内，未过有效线 0.6424。query 表征没有注意力权重通道表达不了的可加信息；导师图里 `→ Prediction` 的位置在本任务上不是瓶颈。

输出：`output/exp_f1o_query_output_head_20260825/hh101_MAHV_queryTM_e3a_f1o_seed2/`

---

## 四·I、F1 中层双向交互（2026-08-26 开训前登记）

> 导师 P0：两塔中间要 `↕`，不是 E3a 的单向 query←context。

**要补的算法缺口**：E3a 只在 Query 塔层间注入检索，context 编码仍 query-independent。

**唯一配置差异**（相对 E3a）：`query_midlayer_bidirectional: false → true`（仍要求 `query_midlayer_injection: true`）。

一套 $W_Q,W_K$ 打出 $S\in\mathbb{R}^{B\times N\times L}$：

- c→q：$W^{(q)}=\lambda A_q\,\mathrm{zscore}_{L}(S)$，掩码 `context_mask`
- q→c：$W^{(c)}=\lambda A_c\,\mathrm{zscore}_{N}(S^\top)$，掩码 `query_mask`

只交换 TimeMixer scale-0；粗尺度不参与。$A_q$（$L\times L$）与 $A_c$（$N\times N$）零初始化，两个 `out_proj` 常规初始化（E3a 已证双零初始化死锁）。工程上用 `TimeMixer.forward` 的 `encoder_block_hook` 做交错前向，`enc_in==1` 时写回可逆，否则直接报错。

**预登记判读**：对照 E3a 0.6498 与 F1o。这是导师 P0，打平也必须报——它回答「交互该单向还是双向」。低于 0.6424 算有效；落在 ±0.0074 带宽内判平。

**开训前检查**（`tests/test_f1_bidirectional.py`，10 项全过）：关闭时与 E3a 逐位相同；step-0 与关闭逐位相同；`A_q`/`A_c` 有非零梯度；context padding 与 query 设备 ID padding 都不变；`effective_flags` 报 `bidirectional_injection_layers=2`。

**排队**：等 F1o 释放 GPU 后由 `run_f1o_f1_g1_queue.sh` 开跑。配置 `configs/hh101_f1_bidirectional.yml`。

**结果（2026-08-27 02:48 完成，早停 ep17，best ep7，约 11.6 h）**

| | val pooled | val macro | test pooled | test macro |
|---|---|---|---|---|
| E3a | 0.6498 | 0.5886 | 0.6883 | 0.6048 |
| F1o | 0.6434 | 0.5814 | 0.6842 | 0.5970 |
| F1 | **0.6430** | 0.5891 | **0.6699** | 0.5958 |

**判读：平（相对 E3a 与 F1o）。** val pooled Δ −0.0068，未过 0.6424。双向与单向几乎同一条 val 曲线（best 都在 ep7，0.6430 vs 0.6434）。test pooled 0.6699 好于 E3a 0.6883，但预登记主指标是 val pooled，不能据此改判。结论：在本任务上，把交互改成双向没有超出单向 E3a 的带宽。

输出：`output/exp_f1_bidirectional_20260826/hh101_MAHV_queryTM_e3a_f1_seed2/`

---

## 四·J、G1 unseen-device 文本 embedding（2026-08-26 开训前登记）

> 导师 P3：文本 embedding 的目标是泛化，不是涨点。

**要补的算法缺口**：learned lookup 无法处理从未作为 query 目标出现的设备。历史上按涨点评价 semantic 掉了 0.088，判据本身就是错的。

**切分**（context 仍见全部 15 个 LS）：

- train query：LS001/002/005/006/008/010/011/013/014/015/016（11 个）
- val/test query：LS003 living、LS004 kitchen、LS009 hallway、LS012 bedroom（4 个，四个不同房间）

架构固定为 E3a，唯一变量是 `device_embedding_mode: learned | semantic`。

**文本**：`metadata/device_semantics/hh101.yml` 为每个 LS 写了可区分的 area+placement。去掉编号后无碰撞。MiniLM npz 离线余弦 max=0.9807（E4 闸门失败时是精确 1.0）。

**工程修复（G1 前置，默认路径不变）**：

1. `tests/test_semantic_device_embedding.py` 的仓库根改为 `parents[1]`，元数据改读 `metadata/device_semantics/hh101.yml`。
2. TimeMixer 认 `sensor_embeddings`，双塔原先只传 `device_emb`——语义向量进不了 context 塔。现两者都传。这是 G1 能成立的前提，learned 路径不受影响。
3. `QueryConfig.query_sensors_by_split`：未配置时 `_query_cfg_for_split` 返回原对象，历史实验不变。

**预登记判读**：主看 held-out 4 设备的 macro nRMSE，semantic vs learned vs last-value。**允许整体掉点**。semantic 在 held-out 上明显强于 learned 才算导师要的结论。

**排队**：F1 之后跑 learned，再跑 semantic。last-value 已用 G1 配置在 CPU 上先跑完（切分生效：val/test 只有 held-out 4 设备）。

**last-value 基线（G1 切分，已完成）**

| | val pooled | val macro | test pooled | test macro |
|---|---|---|---|---|
| train_mean | 0.8292 | 0.7975 | 0.8107 | 0.7858 |
| last_value | **0.6194** | **0.5692** | **0.6100** | **0.5453** |

per-device val last_value：LS003 0.781、LS004 0.501、LS009 0.491、LS012 0.503。注意这是 4 设备子集上的数字，不能直接和 E3a 全 15 设备的 0.6498 比。G1 模型必须在 **同一 4 设备 val/test** 上对照这张表。

**结果（learned 2026-08-27 13:13，semantic 2026-08-28 00:05；队列 00:08 结束）**

held-out 4 设备（LS003 living / LS004 kitchen / LS009 hallway / LS012 bedroom）：

| | val pooled | val macro | test pooled | test macro |
|---|---|---|---|---|
| last_value | 0.6194 | 0.5692 | 0.6100 | 0.5453 |
| G1 learned | 0.7228 | 0.6468 | 0.7116 | 0.6527 |
| G1 semantic | **0.6740** | **0.5958** | **0.6373** | **0.5860** |

val per-device nRMSE：

| | LS003 | LS004 | LS009 | LS012 |
|---|---|---|---|---|
| last_value | 0.781 | 0.501 | 0.491 | 0.503 |
| learned | 0.935 | 0.491 | 0.561 | 0.600 |
| semantic | 0.893 | 0.472 | 0.506 | 0.512 |

**判读：**

1. **semantic 明显强于 learned**（val macro −0.051，test macro −0.067）。导师要的泛化结论成立：没见过的设备用文本向量能出数，ID 查表不行。
2. **semantic 仍弱于 last-value**（val macro +0.027，test macro +0.041）。文本 embedding 解决了「换设备就废」的问题，但还没变成比 persistence 更好的预测器。
3. 四个房间上 semantic 全面优于 learned；相对 last-value，厨房/走廊/卧室接近，客厅 LS003 仍是短板（val 0.893 vs 0.781）。

learned best ep16；semantic best ep17；两跑都满 20 epoch。输出：`output/exp_g1_heldout_20260826/`

### G1 补测：变化点专项评估（change-only，2026-08-29）

**动机（导师 8/28）**：任务预测未来 30 分钟灯光读数，光照短时间内多数不变；last-value 在不变点上误差恒为 0，整体指标被这些点拉低。导师要求排除不变点、专看有变化的 query 才能比出差别。

**方法**：`src/eval_change_only.py`。对每个有效 query 点取 delta = |target − last_value|（归一化空间，σ = 该设备训练集标准差；last_value 实现与 `run_constant_baselines.py` 逐位一致）。按 delta 分档报告模型与 last-value 的 macro nRMSE。context 中无该设备读数的 fallback 点（val 7085 / test 9376，<1.2%）无 last_value，从各档排除。逐点数组存 npz，换阈值无需重跑前向。三个 checkpoint 复用不重训：G1 semantic、G1 learned、E3a（同一 held-out 切分下评估，作为「见过这 4 设备」的上界）。三跑的 last_value 列逐位一致（sanity 通过）。

**结果（held-out 4 设备，macro nRMSE）**：

VAL（总 884209 点）：

| 子集 | n 占比 | last_value | G1 semantic | G1 learned | E3a(见过) |
|---|---|---|---|---|---|
| 全部 | 100% | **0.5692** | 0.5958 | 0.6468 | 0.5573 |
| 完全不变 delta=0 | 13.0% | 0.0000 | 0.5492 | 0.6553 | 0.4810 |
| 有变化 delta>0 | 86.2% | 0.6091 | **0.6071** | 0.6482 | 0.5700 |
| delta>0.1σ | 73.2% | 0.6642 | **0.6137** | 0.6526 | 0.5867 |
| delta>0.25σ | 44.9% | 0.8342 | **0.6530** | 0.6727 | 0.6464 |
| delta>0.5σ | 22.0% | 1.1447 | **0.7380** | 0.7411 | 0.7691 |
| delta>1σ | 9.4% | 1.4496 | 0.8356 | **0.8246** | 0.8951 |

TEST（总 835833 点）：

| 子集 | n 占比 | last_value | G1 semantic | G1 learned | E3a(见过) |
|---|---|---|---|---|---|
| 全部 | 100% | **0.5453** | 0.5860 | 0.6527 | 0.5620 |
| 完全不变 delta=0 | 12.7% | 0.0000 | 0.5177 | 0.6382 | 0.4698 |
| 有变化 delta>0 | 86.1% | **0.5831** | 0.5983 | 0.6564 | 0.5756 |
| delta>0.1σ | 71.4% | 0.6412 | **0.6064** | 0.6646 | 0.5952 |
| delta>0.25σ | 41.5% | 0.8283 | **0.6412** | 0.6912 | 0.6546 |
| delta>0.5σ | 19.6% | 1.1569 | **0.7366** | 0.7758 | 0.7721 |
| delta>1σ | 8.6% | 1.5080 | 0.8778 | **0.8664** | 0.9355 |

test delta>0.5σ per-device（semantic vs last_value）：LS003 0.983/1.793、LS004 0.709/1.082、LS009 0.652/0.905、LS012 0.603/0.848——4 设备全部单独跑赢，val 同样全胜。

**判读：**

1. **导师猜想成立且量化了**：完全不变的点只占 13%，但「不变或微变」（delta≤0.25σ）合计约 55–58%，last-value 的整体优势全部来自这部分点。
2. **排除不变点后排名反转**：delta>0.1σ 起 semantic 全面超过 last-value；变化越大差距越大——delta>1σ 时 last-value 1.45/1.51，semantic 0.84/0.88（好约 40%）。模型确实从 context 学到了变化规律，不是 persistence 的近似。
3. **大变化点上 semantic 甚至超过 E3a（见过设备）**：delta>0.5σ 起 semantic ≤ E3a。E3a 的优势集中在不变/微变点（它对见过的设备更会「按兵不动」）。
4. 整体指标上模型输 last-value 的旧结论不变，但归因清楚了：输在不变点上模型不敢输出恒等，赢在变化点。后续若把「不变」显式建模（如分类头判变/不变 + 回归头出幅度），整体指标有明确提升空间。

输出：`output/exp_g1_heldout_20260826/change_only/`（3 个 json + 6 个逐点 npz）。

### G1 补测 2：分型数据量统计 + 免训练校准（2026-09-01，按导师意见）

**动机（导师 9/1）**：① 统计不同变化类型的数据量；② 「完全不变的太多了」→ 怀疑是 MSE loss 的问题，建议校准 / 加分类器 / 参考时序滤波（smoother）。

**脚本**：`src/analyze_change_stats_calibration.py`（npz 离线分析 + 校准）、`src/train_split_delta_stats.py`（train split 分布，GPU 扫 loader 不跑模型）。

**① 数据量分型（delta = |target − last_value|，σ 单位）**

train split（11 台训练 query 设备，2622 万点）：delta=0 占 **18.4%**，≤0.25σ 累计 **61.2%**；>1σ 只占 16.5%，但 last-value 的平方误差 92.5% 集中在这里（>2σ 一档独占 79%）。held-out val/test（4 台）：delta=0 占 13%，≤0.25σ 累计 55–58%；LS003 不变占比最高（22%）。σ 物理量：LS003 6.45 / LS004 10.40 / LS009 14.01 / LS012 15.59 lux。**导师直觉确认：训练时 MSE 看到的目标六成几乎不动。**

误差质量分解（val，semantic）：模型的平方误差摊在各档（每档 6–28%），其中 12% 花在「本该原样输出」的不变点上（模型在不变点偏离恒等的 RMS 高达 0.645σ）；last-value 的误差 71.5% 集中在 >1σ 的 9.5% 的点。两者互补 → 后处理融合有空间。

**② 免训练校准（参数只在 val 上定，test 原封不动）**

- shrink：`pred' = last + α·(pred − last)`，α 闭式最小二乘 = **0.425**（semantic）。即最优线性融合只取模型预测变化量的 43%——方向有信息、幅度过噪的典型诊断（α = cov/var < 1）。形式上等价于固定增益地在 persistence 与模型间做一阶滤波，正对导师说的 smoother。
- gate：|pred−last| ≤ τσ 时输出 last（分类器方案的零参数近似），val 选出 τ=1.0σ。
- gate+shrink：叠加。

held-out 4 设备，全部点：

| 方法 | val pooled | val macro | test pooled | test macro |
|---|---|---|---|---|
| last_value | 0.6178 | 0.5677 | 0.6083 | 0.5427 |
| semantic raw | 0.6740 | 0.5958 | 0.6373 | 0.5860 |
| semantic + shrink | **0.5419** | **0.4974** | **0.5207** | **0.4740** |
| semantic + gate | 0.6607 | 0.5950 | 0.5961 | 0.5424 |
| semantic + gate+shrink | 0.5691 | 0.5392 | 0.5374 | 0.5008 |

（此表 last_value 与上文 0.6194/0.5692 略有差异：本表在 fallback 点保留模型原预测而非退回 train_mean，保证五行口径一致。）

test 分档 nRMSE（shrink vs last-value）：(0.5,1]σ 0.575/0.709，(1,2]σ 1.139/1.471，>2σ 1.626/2.199——大变化档全胜；微变档 last-value 仍占优（(0.1,0.25]σ 0.303/0.164），但误差质量小。相对 raw，shrink 只在 (1,2] 与 >2σ 两档略退（0.853→1.139、1.032→1.626），换来其余全部档大幅改善。

同法应用于另两个 checkpoint 同样有效：learned raw→shrink test pooled 0.7116→0.5397；E3a(见过) 0.5976→0.5246（α=0.523）。

**判读：**

1. **一个参数的校准就让 semantic 整体全面反超 last-value**（test pooled 0.521 vs 0.608，macro 0.474 vs 0.543），并且不牺牲对大变化的优势（每个 >0.5σ 档仍显著优于 last-value）。「模型整体不如 persistence」的说法自 9/1 起作废，准确说法是「未校准的模型不如 persistence」。
2. 归因与导师判断一致：MSE 学条件均值，训练目标 61% 几乎不动，双峰（不动/跳变）下条件均值两头不讨好；模型输出的变化量方向有信息、幅度带 ~2.4 倍噪声，最优线性收缩即修复大半。
3. gate（分类器的零参近似）收益小于 shrink；**训练一个「变不变」判别头 + 幅度回归（hurdle 结构）是 shrink 的可学习升级**，列入下一步。其他备选：加权 MSE / quantile loss / 预测 delta 而非绝对值。
4. 边界：α 是全局单参、在 held-out val 上拟合（test 未动，结论干净）；严格零样本版见下一条补测。

**零样本严格版补测（同日）**：新配置 `configs/hh101_g1_semantic_trainval_alphafit.yml`（唯一差异：val/test 的 query 目标改回 11 台训练设备，仅用于拟 α），semantic checkpoint 在 11 台训练设备 val（297 万有效点）上拟出 **α=0.832**，原封不动搬到 held-out 4 台：val pooled 0.6116 / macro 0.5467，test pooled 0.5785 / macro 0.5322——四个数仍全部优于 last-value（0.6178/0.5677/0.6083/0.5427），但 test pooled 优势从 14% 缩到 5%。**预登记时「α 跨设备组稳定」的预期被证伪**：0.37–0.52 的窄带只是同设备组内跨 checkpoint 的稳定，跨设备组 α 从 0.43 跳到 0.83——模型对见过设备的幅度基本可信（收 17%），对没见过的设备幅度噪声大（要收 57%）。结论修正为：零样本声明成立但优势 5%；0.52 那档成绩需要新设备的少量标注数据拟一个标量（少样本校准），部署代价低但口径要说清。

输出：`output/exp_g1_heldout_20260826/change_only/stats_calibration.json`、`train_split_delta_stats.json`、`alpha_zero_shot_check.json`、`g1_semantic_trainval_val_points.npz`。

### G2a 后训练条件校正器（2026-09-02，按导师「非正态 / 后训练 / reward model」意见）

**动机（导师 9/2）**：target 条件分布非正态（0 处尖峰 + 重尾，§G1 补测 2 已量化），MSE 有问题；建议换 loss 或「后训练的东西」（reward model 思路）。分析结论：字面 reward model + RL 在标量回归下退化为再学一个预测器，取其合理内核 = 训一个后置模型修正冻结基座的输出。即把常数 α 升级为条件 α(x)。

**预登记判据**（见 plans/后训练校正器实验计划，开跑前定）：held-out test pooled < 0.579（常数零样本）记为有效；接近 0.521（少样本上界）记为「零样本差距被特征解释」。

**方法**：`src/g2a_cache_features.py` 缓存逐点 pred/last/target + 7 维因果特征（|pred−last|、ctx_std、log 设备事件数、last−ctx_mean、log 距上次读数时长、horizon、时刻正余弦；全部推断时可得，不看未来）。`src/g2a_train_calibrator.py` 拟合 pred' = last + α(x)·(pred−last) 的三个嵌套变体：const（闭式标量，= 9/1 零样本基线）、linear（闭式最小二乘）、mlp（9→64→64→1，1.5·sigmoid，40 epoch，内部 80/20 早停）。**拟合与选型只用 11 台训练设备的 val（297 万点），held-out 4 台任何数据不参与**。sanity：const 精确复现 9/1 的 0.6116/0.5785；缓存 pred/last/target 与旧 npz 逐位一致。

**结果（held-out 4 台，全部点，零样本）**：

| 方法 | val pooled | val macro | test pooled | test macro |
|---|---|---|---|---|
| last_value | 0.6178 | 0.5677 | 0.6083 | 0.5427 |
| raw | 0.6740 | 0.5958 | 0.6373 | 0.5860 |
| const α=0.83（9/1 基线） | 0.6116 | 0.5467 | 0.5785 | 0.5322 |
| linear α(x) | 0.5451 | 0.5000 | 0.5107 | 0.4717 |
| **mlp α(x)** | **0.5060** | **0.4726** | **0.4890** | **0.4559** |

**判读：**

1. **判据大幅通过**：mlp 零样本 test pooled 0.4890 < 0.579，且**超过了少样本常数上界 0.521**——「新设备标注数据换 α」的必要性被特征化的条件校正完全替代，零样本口径下即拿到全部收益再多赚一截。相对 last-value 优势 20%（0.489 vs 0.608）。
2. 分档无牺牲：中小变化档全面最优（test delta=0 档 0.302 vs const 0.476），>1σ 档 1.06/1.31 仍远好于 last-value 1.47/2.20（比 raw 的 0.85/1.03 略退，与 9/1 同型 trade-off，被其余档收益覆盖）。
3. 特征可解释（linear 权重）：α 随 |pred−last|、距上次读数时长、context 波动性上升；随设备读数密度下降——读数越密 persistence 越强，越久没读数越信模型。方向全部符合直觉。
4. 边界：校正器是后处理，基座数字不变；mlp 40 epoch 时内部 holdout 仍在缓慢下降（每 epoch ~0.0006），未继续压榨；单 seed（校正器自身对 seed 不敏感，闭式 linear 已达 0.511 可作下界佐证）。

输出：`output/exp_g1_heldout_20260826/change_only/g2a_calibrator_results.json`、`g2a_mlp_calibrator.pt`、`g2a_{trainval,heldout}_{val,test}.npz`。

## 四·K、G3 后训练 pilot：序列级 reward model + 预测器微调（2026-09-08 开跑前登记）

**导师 9/8 判定**：G2a 的 α(x) 校正器不是后训练——它只把预测拉向 last-value，没有提升模型。真正的后训练：MSE 预训练好的预测器 → 训一个**序列级判别器**（reward model，输入一段未来序列，输出「是真实序列」的概率）→ 冻结/交替更新判别器、微调预测器使其输出被判为真实（预测器可微，梯度直接回传，无需 RL）。动机：MSE 假设逐点高斯噪声，而 target 分布是「六成不动 + 重尾跳变」，逐点 loss 看不到序列层面的分布形状。论文措辞统一为 post-training / reward model。

**实现**：`src/posttrain_reward_pilot.py`。D 的输入每槽 = [值, 值−last, horizon, 时刻正余弦, 设备 emb]，逐槽 MLP → Conv1d(k=5) → masked mean+max → logit。阶段 1：预测器冻结，训 D 1500 批。阶段 2：微调预测器 2 epoch，loss = MSE + λ·[−log D(pred)]，λ=0.1，lr 4e-6（原 8e-6 的一半），D 默认交替更新（`--freeze-d` 为导师最简版）。基座 = G1 semantic checkpoint，配置 = `hh101_g1_semantic_heldout.yml`（held-out 4 设备评估，与 G1/G2a 同口径）。

**预登记判据**（held-out val，对照 G1 semantic raw：pooled 0.6740，|Δ|≤0.1σ 预测占比与真实 26% 的差距）：
- A（不劣化）：val pooled ≤ 0.6740 + 0.0074（一个种子带宽）；
- B（分布靠近）：预测 |pred−last| ≤ 0.1σ 的占比向真实值 26% 靠近，且 |Δ| 直方图与真实直方图的 L1 距离下降；
- 有效 = A 且 B；仅 B 成立记「分布改善但精度未变」，仍值得进图 3；仅 A 成立记「无效」。
- 边界：单 seed；held-out val 同时用于早停选 epoch（与 G1 一致）。

**状态**：脚本冒烟时机器处于无卡模式（2GB 内存上限、无 CUDA，rc=137），待有卡重启后用 `run_posttrain_pilot.sh` 启动。

**2026-09-24 补记**：9/23 会后另一 agent 在 `/root/autodl-tmp/smart_home_nightly_20260923/` 用新版 G3（条件判别器 `g3_conditional_discriminator.py` + 冻结 D 微调 `g3_frozen_d_pilot.py`，已合回本仓库 `src/`）在 hh103 严格 LOO checkpoint 上跑了三臂 pilot（原 MSE / 纯 MSE 续训 / 冻结 D 微调；D 500 步、G 每臂 200 步、batch 2、只解冻 `projection_layer`、lr 4e-6、λ=0.01）。三臂 test pooled 2.1235 / 2.1235 / 2.1235，到小数第 4 位相同；两臂 `best_step=1`（源验证 nRMSE 从第 1 步起单调微升 1.2600→1.2611），即选出来的就是原模型。**判读：空实验，不构成 G3 的正面或负面证据**。D 500 步准确率 0.86 说明 D 能区分。原规划指定的 hh101 pilot 仍未跑；重做时解冻范围与步数须先在源验证上确认「能动」。

---

## 四·L、严格 30 天 hh103 三组重跑：tail 切片 + context 归一化（2026-09-24 开跑前登记）

**背景（9/23 nightly strict_d30 pilot 的结果与诊断）**。另一 agent 按 `EXPERIMENT_PLAN_PAPER_DECIDED_20260923.md` §8 跑了 hh103 严格协议三组（源房屋全局归一化、源 val 选 checkpoint、目标房屋读数不进训练/选模；数据 `splits_d30`）。同一批 62,583 条 hh103 test 查询、8 台设备、分母 = hh103 30 天训练段逐设备 std：

| 设置 | test pooled | test macro |
|---|---|---|
| 逐设备常数（hh103 30 天训练均值，同口径离线算） | — | 0.83 |
| last-value（逐事件，同口径） | — | 0.47 |
| (1) 单独训 hh103 | 1.155 | 1.159 |
| (2) 联合含 hh103 | 1.743 | 1.637 |
| (3) 留出 hh103 零样本（语义） | 2.124 | 1.923 |

三组全部输给逐设备常数，(1) 也不例外 → 不是零样本失败，是流水线口径问题。两个直接原因：
1. **切片取错段**：`slice_house_days.py` 取每个 split 的**前** N 天。全年 split 按时间切（hh103 train 2012-07-20→2013-04-24，val 4 月底，test 6 月初），30 天训练段落在 2012-07/08，与 2013-06 的 test 相隔 10 个月；单房屋 28k 事件，训练 RMSE 0.58 vs 验证 1.0，过拟合。
2. **global 归一化去掉了设备基线**：strict 模式强制全局 (mean,std)，模型输出全局尺度，每台设备的亮度基线只能靠语义文本推断（文本给不出「这条走廊平时多暗」）；LS001（mean 2.9, std 2.5 lux）一台就把 macro 拉到 5.9。旧协议（逐设备 z-score）是把设备尺度直接喂给模型的。

**本次唯二改动**（其余逐字段同 9/23 strict 配置：seed 2、Adam lr 8e-6、wd 0.05、StepLR(10,0.1)、20 epoch、patience 10、batch 64、E3a + 语义、源 val 选 checkpoint）：
- **A. tail 切片**：`--train-take last`，train 取紧邻 val 的最后 30 天（hh103：2013-03-25→04-24），val/test 仍取各自开头 4 天 → `splits_d30_tail`；**test/val 文件与旧 d30 逐字节相同**（sha256 校验），查询集合不变（identity hash `6de47f4a…`）。
- **B. context 归一化** `value_normalization: context`（`src/casas/dataset.py::_apply_context_normalization`）：每个样本内，逐设备用其在 6h 历史窗口里自己的读数算 (mean, std)，context 值与 query 目标都按 query 设备的窗口统计归一化；窗口里无该设备读数时退回源 train 全局统计（回退率逐设备落盘 `context_norm_fallback_rate`）。std 取 `max(窗口 std, 1.0 × 全局 std)`：CPU 上量过 hh103 tail train 的归一化目标分布，floor=0.1 时 |t| 最大 40（恒暗窗口后开灯），floor=1.0 时 std 0.81、最大 4.1，与 global 口径（max 3.0）相当，因此 floor=1.0 = **「减去设备最近 6 小时均值，尺度取 max(窗口 std, 全局 std)」**。推理时全部可得，不接触目标房屋任何训练读数，strict 隔离不变。反归一化用 batch 里逐点的 `query_norm_mean/std`。
- 归因对照：`loo_hh103_semantic_globalnorm` 只改 A 不改 B。

**参照线（新分母 = tail 训练段逐设备 std，`src/strict_reference_baselines.py`，identity hash 与模型一致）**：常数 pooled 0.647 / macro 0.652；last-value（6h 窗口内最后一条，3.9% 回退常数）0.478 / 0.492。旧三组按新分母重评：(1) 0.875/0.884，(2) 1.235/1.209，(3) 1.470/1.404——仍全部输常数，分母不是主因。

**预登记判读**（hh103 test，pooled 与 macro 同时看）：
- Gate 1（流水线健康）：(1) 单独训 < 常数 0.647/0.652。不过 → 30 天对 hh103 不够或训练预算不够，按计划 §9.1 触发 90 天，不看零样本成绩。
- Gate 2（零样本有信号）：(3) < 常数，且 gap = (3) − (1) < (1) − 常数 的 2 倍量级以内可解释。(3) 若仍 > 常数 → 语义零样本在多房屋上目前不成立，如实上报。
- 归因：(3) vs (3)-globalnorm 的差 = context 归一化的贡献；(3)-globalnorm vs 旧 (3) 按新分母 1.470 的差 = 切片的贡献。
- 参照：last-value 0.478/0.492 是所有模型的现实门槛；进主表前 (1) 至少应接近它。
- 边界：单 seed；三组 epoch 相同但数据量不同（更新步数不同），「相同训练预算」定义待与导师确认后另做对照；hh102:LS024 无源训练期 std 的排除规则沿用 `evaluate.py`（`excluded_devices` 显式列出）。

**首组结果（single_hh103，09:12 出）**：test pooled **0.7530** / macro **0.7684**（旧口径按新分母 0.875/0.884 → 改善 0.12，但**未过 Gate 1** 常数 0.647/0.652）。val 上模型 0.720/0.812 已赢常数 0.957/0.920，test 上输；逐设备：高 std 的 LS003/LS004/LS009 赢常数，低 std 的 LS001/LS002 与稀疏的 LS008（30 天仅 395 条）输。训练曲线：20 epoch 跑满未早停，val RMSE 仍在缓降（0.567→0.518），train 0.593 > val 0.520 → **欠训练**：单房屋 30 天一个 epoch 只有 319 步，20 epoch 共 6.4k 步；LOO/联合一个 epoch 3,455 步，20 epoch 约 69k 步。三组「同 epoch」实际预算差 10 倍，这就是计划 §10.4 的训练预算问题。

**补登记 → 作废（09:45 开跑，10:20 杀掉）预算探针 `single_hh103_ep60`**（只改 epochs 20→60）：开跑后核对 `training_history.csv` 发现 `StepLR(step_size=10, gamma=0.1)` 按 **epoch** 衰减——single 的 lr 在 epoch 10 后已是 8e-7、epoch 20 后 8e-8，多跑 40 epoch 等于没训；前 20 epoch 与已跑组逐位相同（同 seed）。作废，不计入。

**预算差的真实来源**：同样 StepLR(10)，LOO 在 lr 未衰减阶段有 3,455 × 10 = **34.5k 步**，single 只有 319 × 10 = **3.2k 步**（hh101 全年当年约 70k 步）。「同 epoch」在数据量差 10 倍时预算差 10 倍，正式协议应把衰减点与上限都按**更新步数**定义。

**补登记（10:27，并行开跑）步数对齐探针 `single_hh103_stepmatched`**：`epochs 20→216`、`StepLR step_size 10→108`，使 lr 未衰减步数（108 × 319 ≈ 34.5k）与总步数（≈69k）与 LOO 同构；patience 10 不变（早停可提前结束），其余逐字段同 single_hh103。判读同前：过 Gate 1 → 预算问题，正式协议按步数对齐；不过 → 30 天数据不够，触发 90 天。与主队列并行（显存 19.6 / 32 GB），两者都慢约一倍。

### 四·L 结果（2026-09-25 03:00 前已出三组 + 探针；globalnorm 对照仍在跑）

同一批 62,583 条 hh103 test 查询，分母 = tail 30 天训练段逐设备 std：

| 设置 | pooled | macro | 备注 |
|---|---|---|---|
| last-value（6h 内最后一条） | 0.478 | 0.492 | 3.9% 回退常数 |
| 逐设备常数 | 0.647 | 0.652 | Gate 1 门槛 |
| (1) 单独训 hh103 | 0.753 | 0.768 | 20 epoch 跑满，val 仍缓降 |
| (1′) 单独训·步数对齐 | 0.751 | 0.768 | best epoch 26，早停于 36；与 (1) 几乎相同 |
| (2) 联合含 hh103 | 0.787 | 0.806 | |
| (3) 留出 hh103（context） | 0.831 | 0.850 | |
| (3′) 留出·全局归一化 | 待出 | | 归因对照 |

**判读**：
1. **Gate 1 未过**，且步数对齐后成绩不变 → 不是训练预算问题，是 30 天数据不够。按 §9.1 触发 90 天。
2. 排序恢复正常（单独 < 联合 < 零样本），零样本比单独训高 0.08，但三者都在常数之上，gap 不能解释为泛化。
3. **与 hh101 全年 G1 的本质区别（按 delta 分档，见下）**：hh101 时模型只在不变/微变档输 last-value、>0.1σ 全面赢；这次模型**几乎每一档都输**，包括 0.5–2σ 的真变化。预测偏离 last 与真实偏离的相关只有 0.11–0.14，在 test 上拟的收缩 α = 0.07–0.09（hh101 见过设备 0.83）→ 模型没学到变化规律，离开 last-value 的部分基本是噪声；收缩到极限就退化成 last-value（0.475）。导师 9/1–9/2 说的「不变点多 / MSE 抖 / 需校准」是叠加的次要症状（预测 |Δ| 均值 0.43–0.56σ vs 真值 0.31σ，确实更抖），不是本轮输给 last-value 的主因。

| delta 档 | 占比 | last | const | (1) | (2) | (3) |
|---|---|---|---|---|---|---|
| =0 | 10.3% | 0.000 | 0.559 | 0.466 | 0.515 | 0.580 |
| (0,0.1]σ | 14.2% | 0.068 | 0.636 | 0.484 | 0.523 | 0.565 |
| (0.1,0.25]σ | 35.2% | 0.176 | 0.626 | 0.601 | 0.744 | 0.801 |
| (0.25,0.5]σ | 22.7% | 0.364 | 0.574 | 0.752 | 0.881 | 0.925 |
| (0.5,1]σ | 12.6% | 0.729 | 0.657 | 0.962 | 0.843 | 0.880 |
| (1,2]σ | 4.5% | 1.330 | 0.798 | 1.535 | 1.106 | 1.115 |
| >2σ | 0.4% | 3.281 | 2.990 | 2.938 | 3.181 | 3.152 |

4. 切片修正有效：(1) 从旧口径按新分母 0.875/0.884 → 0.753/0.768。context 归一化的单独贡献等 (3′) 出来后与 (3) 相减。

---

## 四·M、严格 90 天 hh103（2026-09-25 03:14 预登记，排队等 §四·L globalnorm 结束后自动开跑）

**触发**：§四·L Gate 1 失败且步数对齐无效 → 按计划 §9.1 转 90 天。**协议不变**：tail 切片（train 取紧邻 val 的最后 90 天，hh103：2013-01-24→04-24，73,384 条；LOO 674,667 条；all6 748,051 条）、context 归一化（floor 1.0）、源 val 选 checkpoint、seed 2、其余超参逐字段同 §四·L；**test 文件与 d30 逐字节相同**（sha256 校验），查询集合不变，成绩可与 30 天直接对比。数据 `splits_d90_tail`，配置 `configs/strict_hh103_d90_tail_ctx/`（`prepare_strict_hh103_days.py --days 90`），输出 `output/exp_strict_hh103_d90_tail_ctx/`。

**参照线（新分母 = 90 天训练段逐设备 std）**：常数 pooled 0.590 / macro 0.604；last-value 0.439 / 0.459（同一查询集合；分母变大所以数字比 30 天口径小，不能跨口径比）。

**闸门顺序（`run_strict_hh103_days.sh 90`）**：先跑 single_hh103（约 1.5–2 h）；pooled 与 macro **都** < 常数 才自动接着跑 loo（约 15–17 h）与 joint（约 18–20 h）；否则写 `GATE1_FAILED` 停止，不烧后两组。判读：
- 过 Gate 1 → 30 天是数据量问题，正式主表 N=90；再看 Gate 2（零样本 < 常数、gap 可解释）。
- 不过 Gate 1 → 切片长度不是瓶颈，问题在归一化/模型/训练配方（lr 8e-6 + StepLR(10) 是为 hh101 全年 7k 步/epoch 定的），下一步改配方前先上报。
- 边界：单 seed；LOO/joint 与 single 同 epoch 但步数差约 9 倍（同 §四·L 预算问题，正式协议待按步数定义）。

**代码**（全部默认关闭/向后兼容，133 项旧单测通过 + 新增 `tests/test_context_normalization.py` 5 项）：`src/slice_house_days.py --train-take`；`src/casas/dataset.py`（context 归一化、`_build_context(return_indices)`、collate 传 `query_norm_*`）；`src/casas/data_module.py`（`value_normalization=context`、strict 允许 context、`inverse_transform_values(norm_mean, norm_std)`）；`src/train.py`（配置接线、逐点反归一化、回退率落盘）；`src/strict_reference_baselines.py`；`prepare_strict_hh103_tail_ctx.py` → `configs/strict_hh103_tail_ctx_20260924/`；`run_strict_hh103_tail_ctx.sh`。输出 `output/exp_strict_hh103_tail_ctx_20260924/{case}/`（`offline_score.json`、`reference_baselines/`、`RESULT_LINE.txt`），状态 `status.log`。

---

## 已知问题（不影响任何已报告数字）

**`tests/test_semantic_device_embedding.py` 已于 2026-08-26 修好（G1 前置）。** 根路径改为 `parents[1]`，hh101.yml 与 MiniLM npz 已补到 `metadata/device_semantics/`。常规回归：`pytest tests/ -q --ignore=tests/test_shapes.py`。

- ⚠️ 语义设备 embedding **在 8 月初的服务器 B 上跑过一次**，见 §三历史锚点表——pre-fix 0.7703 vs 当时 MAHV 基线 0.6828，**掉点 0.088**。按当时 E4a「涨点」判据属搁置；G1 改为 held-out 泛化判据，不再用这条旧数字做结论。
- L2/L3 为单 seed；L3 与 M2 不完全等价（单头 vs 4 头、无 FFN/残差），仅用于归因方向。

输出：`output/exp_e2_ladder_20260817/`；日志：`/root/autodl-tmp/training_logs/e2_ladder_20260817/`、`/root/autodl-tmp/training_logs/e2_L1_rerun_20260819/`。

## 五、已知未修问题（决定不做 P0，记录在案）

1. hour/weekday 特征相位错误（各 split 以最早事件为 0 点，非真实日历）——**已于 2026-08-16 修复（E0.2），见 §四·B**；
2. TimeMixer value 流 Normalize 的 mean/std 仍统计 padding 位置（样本 80%+ 是 padding）——**已于 2026-08-16 修复（E0.1），见 §四·B**；
3. `context_max_len=2149` 奇数长度在 coarse scale 丢最近事件；
4. 默认配置仍为 `time_feature_scale_mode: all_tokens`、`timemixer_denorm_mode: legacy`（fix 实验证明影响 <1%）。

上述问题影响所有行，但行间对比仍公平（同代码同数据）。

5. **已被证伪的 claim（2026-08-19，须从报告撤下）**：原 §8 增量点 2「Key 用元信息而非内容，对内容表征质量更鲁棒」。E2-L2 vs L3 显示 E0 修复后换内容 Key 仅差 0.0008（噪声内）。MAHV 的优势来自 masked z-score 负权 + 序列维 L×L 混合，与 Key 来源无关。
6. **配置未传达到模型的系统性风险**：`create_model` 逐字段手工映射 YAML→`DualTowerConfig`，新增开关漏接线不会报错（E2-L1 因此白跑一次）。已加 `effective_flags` 落盘缓解；根治需改为自动映射或加「配置字段全覆盖」测试。

## 六、代码变更索引

- `baseline-serverB-20260809` tag：B 拷贝的冻结状态；
- `feat: stage-2 query tower and interaction upgrades`：可训练 RFF、Δt 桶 embedding、query self-attention、门控残差、多层 Q←C 堆叠（全部默认关闭，向后兼容，87 tests 通过）；
- `src/run_constant_baselines.py`：M0 三条横线基线；
- `run_stage1_chain.sh`：单 GPU 串行跑队列。
- 2026-09-08（会后，多房屋 + 后训练准备，全部默认不改变既有实验行为）：
  - `src/casas/data_module.py` + `src/train.py`：新增可选 `dataset.vocab_stats_csv`——词表与逐设备归一化统计改从该 CSV 推导（held-out 房屋的设备不在 train_csv 里时必需）；未设置时逐位等价旧行为。
  - `src/prep_house.py`：项目根解析加候选路径（serverC 副本不在主仓库下）；symlink 失败不再中断。已用它生成 hh102/103/104/106 的 full-precision splits（行数与旧版逐一吻合）。
  - `src/slice_house_days.py`、`prepare_multihouse_slices.sh`：按天截短 + 单房屋/全部/留一合并 + 词表统计 CSV + 配置生成，一条命令对任意天数重建（已产出 d30 与 d2）。
  - `src/generate_multihouse_paper_configs.py`、`src/assemble_paper_table1.py`、`run_paper_multihouse_d30.sh`：论文表 1 的 19 个配置（单房屋上限 ×6、联合含 H ×1、留一零样本语义 ×6、留一零样本 ID ×6）、串行脚本与自动汇总。
  - `src/eval_macro_nrmse.py`：输出增加 `per_device_num_points`（多房屋子集重算 pooled 用）。
  - `metadata/device_semantics/hh102–hh106.yml` + npz：按官方平面图人工标注；`hh101.yml` 按平面图重新对齐（旧版另存 `hh101_legacy_20260826_guessed_layout.yml`，G1/G2a 用的旧 npz 不动）；`src/merge_semantic_embeddings.py` 合并为 `multi_hh101_106_minilm_l6_v2.npz`（119 台）。
  - `src/posttrain_reward_pilot.py`、`run_posttrain_pilot.sh`：G3 后训练 pilot（见 §四·K），待有卡运行。
  - `src/g2a_cache_features.py`：缓存增加 `query_time` 与 `device_name`（案例图叠预测用）。
  - `src/case_study_lightpath.py`、`metadata/floorplans/hh101_coords.yml`、`hh103_coords.yml`：论文图 2 生成器（找夜间多房间点灯片段 + 平面图快照 + held-out 曲线叠预测）。
  - `run_multihouse_smoke.sh`：有卡后一键 2 天切片 end-to-end 冒烟。
