# hh103 留出实验的训练期逐设备归一化版本

状态：已于北京时间 2026-10-04 15:25:27 完成，退出码 0；第 16 轮早停，最佳为第 6 轮。hh103 测试 pooled nRMSE=0.593051、macro nRMSE=0.603589，优于旧窗口归一化 LOO 的 0.831418，但未超过设备训练均值回退的 last 0.484676。最终记录见 output/loo_hh103_per_device_train/；反归一化 bug 仍未修改。

## 已确认的实验口径

基于已审计的 hh103 tail30 E3a 留出实验，采用用户确认的两项改动：固定训练期逐设备标准化，以及 `valid_tokens` 时间编码修正。

| 项目 | 本版本 |
|---|---|
| 模型参数训练 | hh101、hh102、hh104、hh105、hh106 的 tail30 训练数据 |
| 验证与 checkpoint 选择 | 上述 5 个源房屋验证集 |
| 目标测试 | 原 hh103 测试集，不改变窗口与查询任务 |
| 源设备标准化 | 每个源设备自己的 tail30 训练读数 mean/std |
| hh103 标准化 | 每个 hh103 设备自己的 tail30 训练读数 mean/std；只应用于目标测试样本 |
| 目标测试样本 | Context 历史输入、监督标签按固定统计标准化；预测结果按相同统计恢复原始单位 |
| mean/std 的估计 | 沿用原逐设备实现：float32、总体标准差 ddof=0；小于 1e-8 或非有限 std 回退 1 |
| 设备缺本窗口历史 | 仍有该设备固定训练统计，不再使用窗口归一化的全局均值回退 |
| 真实设备缺训练统计 | 本协议直接报错，不悄悄用其他设备统计替代 |
| 词表 | 保持原 119 条静态设备元数据及索引 |
| 主干 | E3a semantic；不启用 F1/F1o |
| 时间编码 | `valid_tokens` |
| TimeMixer 内部反归一化 | 保留 `legacy`，本次不修复 |
| 优化配方 | 保持源配置的 Adam、lr=8e-6、weight_decay=0.05、batch=64、20 epoch、patience=10、seed=2 |
| 初始化 | 从头训练，不接着旧窗口归一化 checkpoint 微调 |
| 离线评分 | 保持同一 hh103 tail30 逐设备训练 std，报告 pooled/macro nRMSE |

hh103 训练读数不构成训练 batch，也不构成验证样本或额外历史 Context；进入推理的只有每设备固定 mean/std。推理本身不需要未来标签，标签标准化仅服务评估/损失计算。

本实验应称为“允许目标训练期历史统计校准的留房屋泛化”。它不再是禁止一切目标历史统计的严格 source-only zero-shot。相对旧留出配置同时改变归一化与时间编码，不能将两项合计收益全部归于归一化。

## 隔离位置与文件

完整可执行代码副本在服务器：

```text
/root/autodl-tmp/hh103_per_device_train_norm_20261003/
```

原 `/root/serverC_two_tower` 的源码、配置和结果保持原样。副本复制其 Python 源文件和 YAML 依赖；数据及语义 embedding 仍只读引用原资产，并记录 SHA256。

本地同名目录保留修改的源文件、原文件、配置、测试、检查脚本和 patch，用于审阅；本地不是完整训练仓库。完整依赖文件在服务器副本中。

| 文件 | 用途 |
|---|---|
| `src/casas/data_module.py` | 新增 `normalization_stats_csv`，将统计来源与词表解耦；严格模式不允许该额外统计入口 |
| `src/train.py` | 配置接线；运行产物保存统计来源及逐设备 mean/std |
| `configs/loo_hh103_per_device_train.yml` | 新实验唯一配置，显式设 valid_tokens 和 legacy |
| `tests/test_train_period_calibration.py` | 隔离、统计、还原、无历史、错误配置及小模型 CPU 前向检查 |
| `tools/preflight.py` | 真实数据只读检查，仅构造较小目标测试 Dataset，不创建预测模型 |
| `checks/preflight.json` | 数据覆盖、逐设备统计、查询计数、还原误差及文件 hash |
| `checks/tests.log` | 测试输出 |
| `checks/original_source_hashes.json` | 原服务器文件指纹，用于确认未改动旧实验 |
| `implementation.patch` | 相对原副本的源码差异 |
| `run_training.sh` | 训练和离线评分入口；已由后台启动器执行 |

统计来源只指定以下两份训练文件；样本训练入口仍只使用第一份：

```yaml
train_csv: multi_loo_hh103_d30_train.csv
val_csv: multi_loo_hh103_d30_val.csv
test_csv: single_hh103_d30_test.csv
value_normalization: per_device
normalization_stats_csv:
  - multi_loo_hh103_d30_train.csv
  - single_hh103_d30_train.csv
strict_source_stats: false
vocab_stats_csv: null
```

## 检查与后续运行

测试使用合成小数据验证：改变目标训练统计不影响源训练/验证数据；改变验证/测试读数不改变任何统计量；无目标设备 Context 时仍使用固定设备统计；缺统计或误把 val/test 指定为统计参考时明确报错。另通过真正的 `train.create_data_module` 和小尺寸 CPU 模型前向检查接线，不进行梯度更新。

真实数据 preflight 检查五源房屋与 hh103 隔离、校准时间早于测试、119 条词表对齐、每台实际设备训练统计覆盖，以及全部 2,311 个目标窗口/62,583 条 Query 的标签标准化还原。此检查不是训练或新模型评估。

已有测试覆盖旧 source-only 和窗口归一化路径，防止新增入口改变旧行为。

本次检查结果：26 项测试通过（9.01 秒）；真实数据所有 112 台实际设备均有训练统计，词表仍为 119 条；2,311 个测试窗口、62,583 条查询保持原规模，标签标准化后还原最大绝对误差为 9.54e-7。具体结果见 `checks/tests.log` 和 `checks/preflight.json`。准备阶段未创建训练输出目录或 checkpoint；用户随后授权启动，当前运行状态见文首及启动记录。

本次后台启动使用以下入口（当前已在运行，请勿重复执行）：

```bash
cd /root/autodl-tmp/hh103_per_device_train_norm_20261003
bash run_training.sh
```

启动脚本检查 CUDA、已审阅的文件指纹及独立输出目录，训练完成再用原评分器计算离线指标。若数据或代码有变化，应先重新检查；不会覆盖旧 checkpoint。

本次仅启动一组后台 GPU 训练，未设置定时任务；首轮连续采样 GPU 利用率 97%–99%，显存约 9.6/32GB，暂不增加同卡并行实验。后续比较 last 时，使用实际 Dataset Context 边界，并在缺自身历史时回退到该设备训练均值；不要混用旧禁止目标统计协议下的源全局均值基线。
