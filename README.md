# Smart-Home-Assistant

用智能家居的光照传感器事件流做预测：给定一栋房屋过去 6 小时的事件，预测未来 30 分钟内每个真实事件的读数。数据是 CASAS 的六栋住宅（hh101 到 hh106），重点是模型没见过的房屋（现在留出 hh103）。

模型是双塔 TimeMixer 加 MAHV（metadata attention hypernetwork，元数据注意力超网络）检索读出，外面包一层查询塔去噪器。

**现在在用的代码和文档都在 [`Two-tower/`](Two-tower/) 目录。** 根目录下的 `src/` 等是更早的代码，这条线不使用。

## 当前结论（2026-12-03）

- 在没见过的房屋 hh103 上，**还没有任何模型赢过 Last 基线**（直接沿用该设备最近一次读数）。
- 在五栋见过的房屋上，各模型的合并指标比 Last 好 14% 到 27%，按设备平均只好 3% 到 7%。这五栋用的是验证集，同时也是选模型用的数据。

指标是 nRMSE（按每个设备训练期均值和标准差归一化后的均方根误差），越小越好。hh103 的归一化用的是它自己训练段的统计量，所以不是严格的零样本。全部是单个随机种子的单次结果。

| 实验臂 | 做法 | hh103（62,583 个查询） | 见过的五栋（2,784,118 个查询） |
|---|---|---|---|
| Last | 沿用该设备最近一次读数 | 0.485 | 1.362 |
| last_residual | 预测相对 Last 的变化量 | 0.496 | 1.165 |
| R1 | 去噪器，从 Last 加噪声出发，回归目标减起点 | 0.503 | 1.173 |
| R5 | 输入 Last，确定性地一步回归 | 0.546 | 0.991 |
| B | 双塔直接回归，不使用 Last | 0.578 | 1.042 |
| R2 | 同 R1，但直接回归目标，采样 10 步 | 0.788 | 0.995 |

各臂的采样预算并不完全相同，设备均值常数和均值收缩两个基线在这张表里还没有补齐。逐房屋结果、分档分析和这些限制见 [STATUS.md](Two-tower/docs/STATUS.md)。

## 文档

| 想知道什么 | 看哪里 |
|---|---|
| 现在卡在哪，下一步做什么 | [Two-tower/docs/STATUS.md](Two-tower/docs/STATUS.md) |
| 模型在数学上算了什么 | [Two-tower/docs/FORMULATION.md](Two-tower/docs/FORMULATION.md) |
| 系统结构图 | [Two-tower/docs/ARCHITECTURE.md](Two-tower/docs/ARCHITECTURE.md) |
| 代码、实验、汇报怎么做 | [Two-tower/docs/PROJECT_STANDARD.md](Two-tower/docs/PROJECT_STANDARD.md) |
| 给 AI 助手的规则和常用命令 | [Two-tower/AGENTS.md](Two-tower/AGENTS.md) |

这些文档由 AI 助手对照代码和结果文件起草，做过两轮核查，仍需负责人逐条核对。

## 代码入口

| 内容 | 文件（相对 `Two-tower/`） |
|---|---|
| 去噪器 | `src/casas/query_denoiser.py` |
| 训练、开训前检查、评估 | `src/train_denoiser.py` |
| 双塔模型 | `src/casas/dual_tower_model.py` |
| 实验配置 | `configs/` |
| 诊断脚本 | `diag_*.py` |

在 `Two-tower/` 目录里运行：

```bash
# 测试（使用合成数据）
python -m pytest tests/test_denoiser.py -q

# 开训前检查：一个 batch 的前向、反向和采样（需要数据）
python src/train_denoiser.py --config configs/R5_last_deterministic.yml

# 训练（需要数据）
python src/train_denoiser.py --config configs/R5_last_deterministic.yml --train
```

运行前要知道：

- 数据、checkpoint 和结果文件不在仓库里。
- 配置里写的是训练服务器上的绝对路径，换机器要先改。
- `tests/test_denoiser.py` 的 15 项通过。`tests/` 里其余测试还有 19 项失败，`test_shapes.py` 和 `test_queue.py` 无法收集。

## 早期记录

下面是本仓库早期单房屋（hh105）流程的修改记录，针对根目录的旧代码，保留备查。

### 修复 config.py

读取 `config.yml` 时改为绝对路径，解决找不到文件的问题。

### 训练 tokenizer

复制 `env.csv` 到 `data/SmartHome/raw/hh105/`，并修正 `env_path` 的解析逻辑。

### 取消对原始 .txt 预处理的依赖

注释掉 `dataset.Preprocess(...)`，直接用已有的 preprocessed 数据。

### SmartHome 数据集类（smarthome.py）

- 新增 batchify / process_chunk 逻辑，生成序列数据并保存。
- 加载数据时允许自动重新生成缺失样本。

### 解决输入维度错误

- `hyper.py` 将 `'SmartHome': [cfg['embedding_size'], cfg['max_length']]` 改为 `'SmartHome': [cfg['batch_size'], 384, 3]`。
- LSTM 取 `data_shape[-1] = 3` 作为 `input_size`。
- 只预测传感器值：`forward` 中 `target_steps = input['data'][:, seq_len:seq_len+pred_len, 1:2]`。
- decoder 输出维度由 hidden 改为 1。

### 修复评估指标

`metric.py` 中 “MSE” 改为直接比较 `predicted_steps` 与 `target`。

### 清理调试打印

清理大量调试打印，只保留形状打印或全部注释。
