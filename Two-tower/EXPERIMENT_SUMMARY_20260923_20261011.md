# hh103 留出实验总结（2026-09-23 → 2026-10-11）

> 整理：2026-10-16。覆盖服务器 `/root/autodl-tmp/` 下 9 月 23 日迁移系统之后的全部实验。
> 每个实验的 README、配置、experiment_record、指标 JSON、测试、工具和代码 patch 在 `experiments/<目录名>/`；
> 最新代码在 `src/`（10-11 快照，是 10-03 以来所有实验代码的严格超集）。训练输出、checkpoint、日志和逐 Query CSV 只在服务器上。

## 1. 任务与协议

- 数据：CASAS hh101–hh106，光照传感器 LS 读数，事件驱动；2012-07-20 ~ 2013-07-25，`splits_d30_tail` 30 天切片。
- 任务：6 小时 Context（全设备事件）→ 未来 30 分钟内给定 `(设备, 时刻)` 的读数。模型 E3a 语义双塔 + TimeMixer 主干 + MAHV 交互。
- 协议：**留出房间（LOO）**。hh101/102/104/105/106 训练与验证，hh103 只做测试（62,583 个 Query，8 个设备）。从 10-03 起允许用 hh103 每设备训练期 mean/std 做归一化校准，README 称之为"允许目标训练期历史统计校准的留房屋泛化"；模型参数不碰 hh103 数据。
- 指标：pooled nRMSE（每设备误差除以该设备训练期 std 后在全部 Query 上合并），macro nRMSE 作护栏。
- 对手：**Last**（Context 中同设备最后一次观测；无历史时回退设备训练均值）。hh103 测试 pooled nRMSE **0.4847**（`time < anchor` 修正后）。
- 固定超参：seed=2，batch=64，Adam lr=8e-6，weight_decay=0.05，StepLR(10, 0.1)，最多 20 epoch，patience=10，梯度裁剪 1.0，从头训练，按源房间验证集选 checkpoint。单次训练约 5 小时（vGPU-32GB）。

## 2. 时间线

| 日期 | 目录 | 改动 | hh103 pooled nRMSE |
|---|---|---|---|
| 09-23/24 | `smart_home_nightly_20260923` | 迁移系统；严格隔离 LOO 基线（窗口归一化）；预登记 G3 判别器 pilot 协议 | 0.831 |
| 09-25 | `hh103_diag_20260925` | 时间编码 `all_tokens`→`valid_tokens`；Last 边界 `time<=anchor`→`time<anchor`；冻结 LOO 校准 | 单房间 0.733；常数校准 0.625 |
| 09-28 | `g3_discriminator_test_audit_20260928` | 审计冻结判别器 D：hh103 真/假未来 accuracy 0.931，AUROC 0.980 | — |
| 10-03 | `hh103_per_device_train_norm_20261003` | 固定训练期逐设备 z-score + valid_tokens | **0.593**（macro 0.604） |
| 10-04 | `g3_full_parameter_20261004` | G3 全参数后训练 MSE + 0.01·BCE(D) vs 纯 MSE 继续训练 | 0.5922 vs 0.5923 |
| 10-05 | `hh103_inverse_affine_20261005` | 修 TimeMixer 内部反归一化（inverse_affine） | 0.607（macro 0.616） |
| 10-09/10 | `hh103_norm_ablation_20261009` | `no_internal`：旁路 TimeMixer 内部归一化；`sample_device`：再加样本内逐设备归一化（**B**） | 0.564 / **0.558** |
| 10-10 | `hh103_b_round2_20261010` | B 上两组：`classification_gate`（分类门控，0.25σ）；`last_residual`（Last 跳连残差） | 0.540 / **0.496** |
| 10-11 | `hh103_separate_gate_expert_20261011` | 拆成独立实验：`gate_only`（只 BCE，0.5σ）；`change_only`（只在大变化点算 MSE） | 分类坍缩；回归仅大变化点赢 Last |

## 3. 各实验要点

### 3.1 诊断（09-25）
- `all_tokens` 把 padding 时间算进尺度，真实 1 小时间隔的相对特征被压到 −0.0036；`valid_tokens` 恢复为 −1.0。
- 旧 Last 用 `time<=anchor`，16% 的 Query 把锚点事件算进历史；修正后 Last 从 0.478 变为 0.484。
- hh103 LS008：49.3% 的 Query 无历史，训练只有 711 条，单独训练 nRMSE 1.291。

### 3.2 归一化（10-03 → 10-09）
- 10-03：窗口归一化 → 固定训练期逐设备 mean/std（float32，ddof=0，std<1e-8 回退 1）。0.831 → 0.593。同时改了时间编码，收益不能全归于归一化。
- 10-05：修内部反归一化 `((z − bias)/weight)·σ + μ`，0.607，略差于不修。
- 10-09 `no_internal`：TimeMixer 内部 normalize/affine/denormalize 全部旁路，0.564。
- 10-09 `sample_device`（B）：模型入口按当前 Context 内 `(sample, device)` 做 `(z − m)/s`，输出端逆回；n<2 恒等，常数窗口只中心化。0.558，目前最好的纯回归模型。per-sample 这一层只带来 0.006。

### 3.3 对抗后训练 G3（10-04，已搁置）
- D：2 层双向 Transformer，输入 [历史 C; 未来 (Q, Y)] 或 [C; (Q, G(C,Q))]，窗口级 logit。冻结后在 hh103 上 accuracy 0.931。
- G3 loss = MSE + 0.01·BCEWithLogits(D(fake), 1)，全参数微调；对照组同步数纯 MSE。测试 0.5922 vs 0.5923，无差异。
- 10-04 会议：D 判得准说明 G 没被 train 动；后训练先放，重点解决分布/归一化。

### 3.4 分类门控（10-10、10-11，已证伪）
- 10-10 `classification_gate`：MAHV 64 维解码表示上加 `Linear(64,1)`，L = MSE(全部有效 Query) + 1.0·BCE(有 Last 的 Query)，标签 `|y_raw − last_raw| > 0.25·σ_train,d`；推理 P(变)≤0.5 输出 Last，否则回归。hh103 0.540。分类 accuracy 0.541，全猜"不变"为 0.592；门控选对比例 0.543；事后 oracle 0.420。
- 10-11 `gate_only`（0.5σ，只 BCE）：源 val F1 0.42 / recall 0.34；hh103 上 TP=2、FP=1、FN=11,067，recall 0.0002，accuracy 0.8156 ≈ 全猜"不变"。
- 10-11 `change_only`（只在大变化点算 MSE）：hh103 大变化点 nRMSE 0.863 vs Last 1.013；无变化点 0.468 vs 0.225；全部 0.563 vs 0.485。
- 结论：**"变不变"的判断不能跨房间迁移**，LOO 协议下门控路线不成立。

### 3.5 Last 残差 / 跳连（10-10，目前最有希望）
- `last_residual`：`ŷ_z = last_z + s_sample,d · r`，target `(y_z − last_z)/s_sample,d`；无同设备 Context 时 `last_z = 0`。不加分类头。
- hh103 **0.496**（macro 0.510），Last 0.485，差 0.011。最佳 epoch 11。
- 分组（固定训练 z 单位，阈值 0.25σ）：

| 分组 | n | last_residual | Last |
|---|---|---|---|
| 有变化 | 24,481 (41%) | **0.720** | 0.734 |
| 无变化 | 35,554 (59%) | 0.210 | **0.136** |
| 无历史 | 2,548 (4%) | 0.664 | **0.584** |

- 变化点已小赢，输在无变化点残差没有收敛到 0。该实验建在 B 上，残差乘了 per-sample std，与 10-04 会议建议的纯跳连 `ŷ = last + r`（不做 per-sample 标准化）尚未分离。
- `analysis_gate_vs_b/`：冻结旧分类器 + 原 B：0.521；冻结分类器 + 残差模型：见 `residual_with_frozen_gate_results.json`。
- `analysis_val_by_house/`：源房间验证集上 B 1.037、classification_gate 1.204、last_residual 1.165，均优于 Last 1.362；到 hh103 全部反转。hh103 变化点占 18%，源房间 32–35%。

## 4. 当前判断

1. 归一化/时间编码贡献了全部收益（0.831 → 0.558），模型结构未动。
2. Last 跳连残差是唯一与 Last 同量级的模型（0.496 vs 0.485）。
3. 分类门控在跨房间协议下不可用。
4. G3 对抗后训练在当前模型质量下无效，已搁置。
5. hh103 比源房间更静态，LOO 难度来自分布偏移而不只是模型能力。

## 5. 未完成

- 干净版跳连：固定逐设备标准化 + 无内部归一化 + 无 per-sample + `ŷ = last + r`。
- EMA 锚点；min-max 到 0~1 的逐设备归一化。
- 后训练 D 在 finetune 前后判别率的对比（`g3_full_parameter_20261004/output/d_fixed_eval_audit.json` 待核对）。
- 同房间未见设备协议；论文用的其他 baseline / ablation；3 seeds。
