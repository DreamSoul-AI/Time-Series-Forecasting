# Codex 交接文档 — Smart-Home Dual-Tower Forecasting

> **2026-09-24 更新（先读这段，其余正文为 9/22 状态）**
>
> - 会议定稿计划改为 `Two-tower/EXPERIMENT_PLAN_PAPER_DECIDED_20260923.md`（含 §10 执行口径补充）；9/8 草案只作历史。
> - 9/23 另一 agent 在 `/root/autodl-tmp/smart_home_nightly_20260923/` 跑了 hh103 严格 30 天三组 + G3 三臂 pilot。三组 test macro 1.159 / 1.637 / 1.923，**全部输给逐设备常数 0.83**（含单独训）；G3 三臂结果相同、`best_step=1`，是空实验。两者都不是可报告结果。诊断见 `EXPERIMENT_LOG.md §四·L`。
> - 已修两处口径并预登记重跑：切片改取紧邻 val 的最后 30 天（`splits_d30_tail`，test 不变）；归一化改 `value_normalization: context`（6h 窗口内逐设备 mean-shift，std 取 max(窗口, 全局)）。参照线脚本 `src/strict_reference_baselines.py`。
> - **正在跑**：`/root/serverC_two_tower/run_strict_hh103_tail_ctx.sh`（single → loo → joint → loo_globalnorm，约 14 h，9/24 08:40 北京时间启动）。状态：`output/exp_strict_hh103_tail_ctx_20260924/status.log`；每组结束会追加一行 `RESULT_LINE`。判读门槛：Gate 1 单独训 < 常数 0.647/0.652；Gate 2 零样本 < 常数。
> - nightly 副本的 strict 代码已合回 `serverC_two_tower/src`（data_module / train / evaluate.py / g3_*），此后只从 `serverC_two_tower` 启动训练。
> - 房屋布局前缀仍未实现；hh101 G3 pilot 仍未跑；六房屋主表未开始。

**日期**：2026-09-22  
**项目**：Duke / Advisor Dr. Enmao Diao — CASAS 智能家居光照传感器事件流预测  
**一句话主张**：一个模型，训在多个房屋、上百个设备上，靠设备的语义描述（房间、位置）理解每条事件，就能泛化到没见过的房屋和设备，不用重训。

本文给后续 agent（Codex / Cursor）接手用：读完应能知道**现在卡在哪、下一步跑什么、哪些数字已经定死、哪些话不能再说**。

---

## 0. 先看这两个目录（不要混）

| 路径 | 角色 | 说明 |
|---|---|---|
| `/root/Smart-Home-Assistant-pushu/` | 工作区 / 文档 / GitHub 源 | Cursor workspace。文档与早期代码在这里。Git remote → `DreamSoul-AI/Time-Series-Forecasting`，分支 `smart-home-dual-tower`（**不是** `main`）。 |
| `/root/serverC_two_tower/` | **真正跑实验的代码副本** | Stage1/E3a/G1/G2a/多房屋流水线、checkpoint、`EXPERIMENT_LOG.md`、启动脚本都在这里。**训练/评估默认在这个目录执行。** |

数据与大产物不在 git 里，在 AutoDL 盘上：

| 路径 | 内容 |
|---|---|
| `/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits/` | 6 房屋全年 full-precision 切分 |
| `.../splits_d30/`、`.../splits_d2/` | 前 30 / 2 天切片 + 合并 CSV |
| `/root/autodl-tmp/casas_hh_raw/floorplans/` | 官方平面图 PNG |
| `/root/autodl-tmp/training_logs/` | 训练日志 |
| `/root/serverC_two_tower/output/` | checkpoint、G1/G2a 结果、空的表 1 骨架 |
| `/root/serverC_two_tower/metadata/device_semantics/` | hh101–106 yml + MiniLM npz |

**当前机器状态（2026-09-22）**：`nvidia-smi` → No devices（无卡模式）。内存约 1Ti，不再是早先的 2GB cgroup；但**没有 CUDA 仍不能训**。有卡重启后再跑脚本。

---

## 1. 任务定义（固定，不要改口径）

- **Context**：过去 **6 小时** 的多设备事件流（变长，pad 到 `context_max_len=2149`）。
- **Query**：未来 **30 分钟** 内每一次真实事件（`query_mode: first`，上限约 548）；不是固定网格、不是「30 分钟后的一个均值」。
- **Target**：该事件设备读数，按设备 train 统计做 **z-score**。
- **主指标**：**pooled nRMSE** + **macro nRMSE**（两列必须同时报）。越小越好。
  - pooled：所有点混在一起（高频设备主导）。
  - macro：每设备先算 nRMSE 再平均（设备等权）。
- **种子带宽**：MAHV 3 seeds val pooled std = **±0.0074**。差距小于它记「平」，不下结论。
- **常数基线**（train mean）：val pooled **0.8150**。模型必须打赢它。
- **last-value**：论文正文**不再当主基线**（导师 9/8）；最多附录。评估脚本里仍可算作参照。

数据：CASAS hh101–hh106，LS（光照）传感器，约 2012-07 → 2013-07。现有 **6 房屋、116 台设备**（hh101:15 / 102:24 / 103:9 / 104:27 / 105:18 / 106:23）。

---

## 2. 模型主干（当前主线 = E3a + 语义）

### 2.1 结构

1. **Context 塔**：TimeMixer，编码历史事件；每条事件加设备 embedding（`sensor_embeddings`）。
2. **Query 塔**：TimeMixer（E1 起换上；相对旧 MLP Query 与 MAHV 打平，说明 Query 塔不是瓶颈）。
3. **中层交互（E3a）**：在 TimeMixer 中间层做 **masked z-score cross linear attention**（MAHV 原语），零初始化；不是 softmax CA。
4. **顶部输出头**：`metadata_attention_hypernetwork`，Key = 设备 emb + 时间编码 + 值投影。

**参数量约 44M（E3a）**。公式与 conditioning 位置见：
- `Two-tower/METHOD_FORMULATION.md`（尤其 **§11 Conditioning**，9/8 新增）
- `/root/serverC_two_tower/METHOD_FORMULATION.md`（可能略旧；以 pushu 的 §11 为准）

### 2.2 语义设备 embedding（G1 起）

`SharedDeviceEmbedding` semantic 模式：

```
yml 四段文本 → 冻结 MiniLM-L6-v2（每段 384）→ concat 1536
→ 可训练 Linear(1536→64, no bias) + LayerNorm
```

两塔 + 输出头共用同一份。ID embedding 作**下界对照**（未见设备无 ID → 不能泛化）。

**重要**：G1/G2a 复现用旧文件 `hh101_all_minilm_l6_v2.npz`。  
多房屋论文跑用按平面图重标的 `hh101_floorplan_*.npz` + `multi_hh101_106_minilm_l6_v2.npz`（119 台）。旧 `hh101.yml` 与官方平面图不一致，已另存 `hh101_legacy_20260826_guessed_layout.yml`，**不要混用**。

### 2.3 MAHV 为什么赢（E2 归因，已定论）

相对标准 softmax CA，三个机制缺一不可：

| 机制 | 大致贡献 |
|---|---|
| masked z-score（允许负权）vs softmax | ~+0.048 |
| 序列维 L×L 再混合 | ~+0.027 |
| 零初始化冷启动 | ~+0.017 |

**已证伪、禁止再写进报告**：「Key 用元信息而非内容更鲁棒」——E0 修 padding 后 L2 vs L3 只差 0.0008。

---

## 3. 已完成实验与关键数字（可写入交接结论）

完整流水账：`/root/serverC_two_tower/EXPERIMENT_LOG.md`。  
周报：`Two-tower/WEEKLY_REPORT_20260828.md`。  
校准小文：`Two-tower/NOTE_CHANGE_ONLY_CALIBRATION_20260901.md`。

### 3.1 见过设备主线（hh101 全 15 设备）

| 模型 | val pooled | val macro | 备注 |
|---|---|---|---|
| 常数 | 0.8150 | 0.7935 | |
| last-value | 0.9300 | **0.6926** | macro 下是朴素强基线 |
| M1 late fusion | 0.7593 | 0.7204 | 赢常数、输 last-value macro |
| M2 softmax CA | 0.7640 | 0.7220 | 同上 |
| MAHV | **0.6634±0.0074** | **0.6087** | 唯一早期有效融合 |
| E1（TM Query） | 0.6644 | 0.6080 | 与 MAHV 打平 |
| **E3a（中层注入）** | **0.6498** | **0.5886** | 相对 E1 −0.0146，主线基座 |

F1o / F1（加性读出 / 双向）：相对 E3a **判平**（未过 0.6424 线）。

### 3.2 G1：held-out 4 设备零样本（泛化主结论）

协议：11 台训练设备当 query 目标；4 台 held-out（按房间挑）只测不训。

| 方法 | val macro | test macro |
|---|---|---|
| last-value | 0.5692 | 0.5453 |
| E3a 见过（同 4 台，上界） | 0.5586 | 0.5633 |
| **G1 semantic** | **0.5958** | **0.5860** |
| G1 learned（下界） | 0.6468 | 0.6527 |

结论：
- semantic ≫ learned（test macro −0.067，约 7–9× 带宽）→ **文本通路能泛化**。
- 相对「learned→见过」的 gap，semantic 收回 **val 58% / test 75%**。
- 全点上仍未过 last-value；**变化点（delta>0.1σ）上 semantic 全面超过 last-value**；>1σ 约好 40%。

Checkpoint：  
`output/exp_g1_heldout_20260826/hh101_E3a_g1_semantic_seed2/checkpoints/best_model.pt`

### 3.3 G1 补测 / G2a 校准（后处理，非「真正后训练」）

- **delta** = \|target − last_value\|（σ 单位）。不变点很多（train 上 delta=0 约 18%，≤0.25σ 约 61%）。
- 收缩：`pred' = last + α(pred − last)`。
- **严格零样本 α**：在 11 台 train 设备 val 上拟得 **α=0.832**，搬到 held-out → test pooled **0.579**（仍赢 last-value 0.608，优势 ~5%）。少样本 α≈0.43 → 0.521（~14%）。跨设备组 α 不稳，旧预期被证伪。
- **G2a 条件 α(x)**：小 MLP `9→64→64→1`，输出 `1.5·sigmoid`；只在 11 台 train val 上训。  
  **零样本 test pooled 0.489 / macro 0.456**，相对 last-value ~**20%**，且超过少样本常数校准 0.521。

**导师 9/8 定性**：G2a **不算**后训练——它把预测往 last-value 拉，没有提升基座模型。真正后训练 = G3（序列判别器）。

### 3.4 数值修复 E0（历史，已生效）

2026-08-16 修了两处会污染所有数字的 bug：
1. TimeMixer Normalize 把 padding 算进 mean/std；
2. 时间相位以 split 最早事件为 0，未对齐日历。

**pre-fix 数字全部作废**；对外只用 post-fix。

---

## 4. 论文规划现状（9/8 会后）

权威草案：`Two-tower/EXPERIMENT_PLAN_PAPER_20260908.md`（已给老师看；表里「待跑」是故意的空模板）。

### 4.1 三张表 + 四张图

- **表 1** held-out 房屋（主表）：单独训上限 / 联合含 H / 零样本语义 / 零样本 ID / gap。**数字全空，待跑。**
- **表 2** held-out 设备：G1 是一行雏形。
- **表 3** 消融（中层、语义→ID、房间级文本、布局 token、后训练）。
- **图 1** gap vs 训练房屋数 K；**图 2** 平面图点灯案例；**图 3** 后训练前后 delta 分布；**图 4** 架构图。

### 4.2 文献边界（写作红线）

详见 `Two-tower/LIT_SURVEY_MULTIHOUSE_20260908.md`。

**不能说**：「首次用文本 embedding 做传感器」——已有 TDOST / SeT-Diff / CHARM / DomusFM。  
**能说**：首个在**多房屋连续读数事件流**上、单模型、任意 (设备,时刻) 查询、**零样本到未见房屋/设备**。

### 4.3 导师待拍板（不要擅自定）

1. 时间切片 N = 30 还是更长？
2. 表 1：6 房屋轮流留出 vs 固定留 2 个？
3. 后训练若只改善分布、nRMSE 持平，是否进主表？
4. 是否扩到 6 房屋以外？

---

## 5. 已打通、尚未出数的工程（P0 待 GPU）

### 5.1 多房屋流水线（数据层已通，训练未跑）

- `prep_house.py`：hh102/103/104/106 full-precision 已生成。
- `prepare_multihouse_slices.sh <days> [eval_days] [epochs]`：截短 → 单房屋/全 6/留一合并 → `vocab_stats_all6_fullyear_train.csv` → 19 个配置。
- 已产出 **d30（正式）** 与 **d2（冒烟）**。
- `configs/paper_multihouse_d{2,30}/`：`single_*`、`joint_all6`、`loo_*_{semantic,learned}`。
- 关键开关：`dataset.vocab_stats_csv`（held-out 房屋词表）；`query_config.group_key: house`；语义 npz = `multi_hh101_106_minilm_l6_v2.npz`。
- `assemble_paper_table1.py` 会汇总；当前 `output/exp_paper_multihouse_d30/table1_*.md` 全是 `-`。

CPU 上验证过留一 hh103 数据路径：词表 116、val 的 query/context 只来自 hh103。

### 5.2 G3 后训练 pilot（代码齐，未跑）

- 脚本：`src/posttrain_reward_pilot.py`，启动：`./run_posttrain_pilot.sh`
- 基座：G1 semantic checkpoint + `hh101_g1_semantic_heldout.yml`
- 阶段 1：冻预测器，训序列判别器 D（1500 batch）
- 阶段 2：微调预测器 2 epoch，`MSE + λ(−log D(pred))`，λ=0.1，lr=4e-6；默认交替更新 D（`--freeze-d` = 导师最简版）
- **预登记判据**（EXPERIMENT_LOG §四·K）：
  - A：val pooled ≤ 0.6740 + 0.0074
  - B：预测 \|Δ\|≤0.1σ 占比靠近真实 ~26%，且直方图 L1 下降
  - 有效 = A∧B；仅 B → 「分布改善」可进图 3

冒烟曾因无卡 rc=137 被杀。

### 5.3 案例可视化

- `src/case_study_lightpath.py` + `metadata/floorplans/hh101_coords.yml`（及 hh103）
- Demo 真值图：`Two-tower/figures/case_hh101_20130723_2145_truth_only.png`
- 叠预测需要带 `query_time`/`device_name` 的 npz（`g2a_cache_features.py` 已更新字段，需有卡重刷）

### 5.4 布局 token 前置（设计有、代码未做）

METHOD_FORMULATION §11.3：房屋级 MiniLM token 拼在 context 最前。表 3 一行，实现量小，等表 1 主线后再做。

---

## 6. 有卡后建议执行顺序

在 **`/root/serverC_two_tower`** 下：

```bash
# 0) 确认 GPU
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'"

# 1) 多房屋冒烟（2 天切片、1 epoch）
./run_multihouse_smoke.sh

# 2) G3 后训练 pilot（先脚本内 smoke，再 full）
./run_posttrain_pilot.sh

# 3) 导师批准 N 与协议后：正式表 1（约数天 GPU）
./run_paper_multihouse_d30.sh
# 或先改天数：./prepare_multihouse_slices.sh <N> && 再生配置
```

若 AutoDL 又掉回「无卡 + 2GB」：任何加载大数据集的进程都会 OOM kill；先让用户切回有卡实例，不要空转排障。

---

## 7. 工作约定（跟导师/写代码时）

1. **预登记判据**：开跑前写进 `EXPERIMENT_LOG.md`，跑完按判据判，不事后改口径。
2. **单因素**：一次只改一个开关；新 YAML 字段必须接到 `DualTowerConfig`（漏接线不报错——曾白跑 E2-L1）。
3. **给老师的文字**：白话、短、不用「您」、飞书友好（表格单元格避免复杂 markdown）。
4. **G2b hurdle loss / 换 loss 重训**：老师没点名，**不做**，除非明确要求。
5. **last-value**：附录可以，正文主表用四条基线（单独 / 联合含 H / 零样本语义 / 零样本 ID）。
6. **论文措辞**：post-training / reward model，不要写 GAN。
7. **不要改**已报告数字对应的数据路径与旧 semantic npz（G1 复现）。

---

## 8. 文档索引（按用途）

| 文件 | 用途 |
|---|---|
| `/root/serverC_two_tower/EXPERIMENT_LOG.md` | **实验真相源**（数字、判据、代码变更索引） |
| `Two-tower/EXPERIMENT_PLAN_PAPER_20260908.md` | 给老师的论文实验草案 |
| `Two-tower/METHOD_FORMULATION.md` | 公式 + §11 conditioning |
| `Two-tower/NOTE_CHANGE_ONLY_CALIBRATION_20260901.md` | change-only + α / G2a 白话 |
| `Two-tower/WEEKLY_REPORT_20260828.md` | F1o/F1/G1 周报 |
| `Two-tower/LIT_SURVEY_MULTIHOUSE_20260908.md` | 文献边界 |
| `Two-tower/RESULTS_F1o_F1_G1_20260828.md` | 结果短表 |
| `paper/iclr2026/` | 论文草稿骨架（偏旧，数字以 LOG 为准） |

过时勿当现状：`NEXT_EXPERIMENT_PLAN_20260816/24.md`、`NEXT_STEPS_20260825.md` 中大量条目已被 E3a/G1/G2a/论文计划取代。

---

## 9. GitHub / 简历相关

- 公开仓：[DreamSoul-AI/Time-Series-Forecasting](https://github.com/DreamSoul-AI/Time-Series-Forecasting)
- 本项目推在分支 **`smart-home-dual-tower`**（未覆盖 `main`；`main` 仍是旧 RPipe/TimeMixer 多同学 PR 历史）。
- 推送账号：`seanpushu`（有 push/maintain，无 admin）。
- `.gitignore` 已排除：`data/`、`*.pt`、`output/`、`aux-rcv/`、`Two-tower-semantic-pilot-20260730/`、本地绝对路径 symlink。
- 简历可用数字（已跑通）：dual-tower TimeMixer；6h→30min；4 held-out 设备 semantic 收回 58–75% gap；G2a 零样本 test nRMSE 0.489 vs last-value 0.608（~20%）。**不要写多房屋表 1 数字**（还没跑）。

---

## 10. 已知坑

1. **无卡模式**：加载 CASAS 会被 kill；先查 `torch.cuda.is_available()`。
2. **嵌套空 git**：`Two-tower/Two-tower/.git` 是空壳，已 ignore。
3. **绝对路径 symlink**：`data`、`Time-Series-Library`、`Two-tower/output` 指向 `/root/autodl-tmp/...`，不进公开仓。
4. **hh101 语义双版本**：legacy（G1）vs floorplan（多房屋）——混用会 silently 错。
5. **配置未自动映射**：YAML 新键必须手写进 `create_model`；用 `effective_flags` 落盘核对。
6. **飞书空表**：计划文档里空单元格会被飞书吃掉；已改成「待跑」占位。
7. **代理**：本机默认 `HTTP(S)_PROXY=127.0.0.1:18081` 常导致 git push 失败；对 GitHub 用 `env -u HTTP_PROXY -u HTTPS_PROXY ...` 且 `git -c http.version=HTTP/1.1`。

---

## 11. 接手第一小时 checklist

- [ ] 读 `EXPERIMENT_LOG.md` §四·G（E3a）、§四·J（G1）、§四·K（G3）、§六（9/8 代码索引）
- [ ] 读 `EXPERIMENT_PLAN_PAPER_20260908.md` 全文
- [ ] 确认 GPU：`nvidia-smi` + `torch.cuda.is_available()`
- [ ] 有卡则跑 `./run_multihouse_smoke.sh`，再 `./run_posttrain_pilot.sh`
- [ ] 等导师拍板 N / LOO 协议后再 `./run_paper_multihouse_d30.sh`
- [ ] 新结果写回 `EXPERIMENT_LOG.md`，并更新计划表里的「待跑」

---

## 12. 一句话进度条

**见过设备上的结构主线（E3a）和单房屋 held-out 设备语义泛化（G1）+ 条件校准（G2a）已完成并有定论；论文需要的多房屋表 1 与真正的后训练（G3）代码已齐、数据已切片，卡在 GPU 与导师对 N/协议的拍板；布局 token 与消融表 3 尚未开工。**
