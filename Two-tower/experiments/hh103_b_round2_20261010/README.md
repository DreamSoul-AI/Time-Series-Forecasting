# B 基础上的第二轮：变化分类门控 / Last 残差预测

2026-10-10。两组从头训练，不加载 B checkpoint。用户已确认阈值为设备训练期 std 的 0.25 倍，分类损失权重为 1。

## 不变的设置

基线：`/root/autodl-tmp/hh103_norm_ablation_20261009/output/sample_device`（B）。
源房间 hh101/hh102/hh104/hh105/hh106 训练、验证；hh103 测试。hh103 的历史训练段只提供逐设备固定 mean/std，不参与训练损失。窗口、有效 token 时间编码、语义 embedding、E3a/MAHV 主干保持 B 设置。

- 固定训练期逐设备标准化：`z = (x − μ_train,d) / σ_train,d`。
- TimeMixer 内部 normalize/affine/denormalize 全部旁路。
- 模型入口：用当前样本实际 Context 内各设备的有效读数，分别计算 `m_sample,d`、`s_sample,d`，输入 `(z − m_sample,d) / s_sample,d`。
- 样本设备历史不足 2 点：`m=0, s=1`；常数窗口：保留中心化、`s=1`；正 std 最低 1e−5。
- seed=2、batch=64、Adam lr=8e−6、weight_decay=0.05、StepLR(10,0.1)、最多 20 epochs、patience=10。其余数据/训练设置与 B 相同。
- 共享参数初始化和初始化后的随机数状态保持与 B 一致；额外分类头不改变它们。未对残差头额外做零初始化。

## Last 的精确定义

每个 Query 对应设备在该样本**实际选入的 Context** 中，取时间最新的有效观测；时间相同时取 Context 中位置最后的观测。不得读取未来标签或 Context 之外的事件。

没有该设备的 Context：固定训练标准化单位下 Last=0，即设备训练期均值。分类组此时不计算 BCE、不使用门控，直接用回归头；残差组相对这一回退值预测。

与 B 完全相同的 62,583 个 hh103 测试 Query 上，复核 Last pooled nRMSE=0.4846763302；其中 2,548 个 Query 无同设备 Context。

## 实验一：classification_gate

**原始单位**生成监督标签：

`c = 1[ |y_raw − last_raw| > 0.25 × σ_train,d ]`

等于阈值归为“不变”。数据集使用原始读数和固定训练期 std 直接计算标签，绝不使用样本 std 或 TimeMixer 内部尺度。旧的 `target_binary`（读数是否超过固定值）不用于这个任务；新增独立 `target_change`。

在原 MAHV Query 对应的 64 维解码表示上新增 `Linear(64,1)`，输出变化 logit；原回归头保留。

`L = mean_valid_queries[(ŷ_reg,z − y_z)²] + 1 × mean_queries_with_last[BCEWithLogits(logit, c)]`

MSE 覆盖全部有效 Query，不按真实变化标签筛选，也不经过硬门控。回归输出仍按 B 还原：`ŷ_reg,z = s_sample,d × f + m_sample,d`。

推理与验证：

| 条件 | 最终预测（固定训练标准化单位） |
|---|---|
| 有 Last 且 sigmoid(logit) ≤ 0.5 | last_z |
| 有 Last 且 sigmoid(logit) > 0.5 | ŷ_reg,z |
| 没有 Last | ŷ_reg,z |

以源验证集**最终门控预测**的 pooled RMSE 选择 checkpoint。0.25 标签阈值、1.0 BCE 权重、0.5 概率阈值都预先固定，不在 hh103 测试结果上调参。

## 实验二：last_residual

独立模型，无分类头、无 BCE。模型输出 `r`，表示样本归一化空间中的相对 Last 变化：

`r_target = (y_z − last_z) / s_sample,d`

`ŷ_z = last_z + s_sample,d × r`

**残差还原只乘 std，不加样本 mean。** 输入仍保持 B 原样，不把 Context 全部改为减 Last。数据集可以保持 `target_reg=y_z`，通过输出端加 Last 后计算 MSE，与预测差值等价：

`L = mean[(last_z + s_sample,d × r − y_z)²]`

`  = mean[(s_sample,d × r − (y_z − last_z))²]`

维持 B 的固定训练标准化单位损失；不直接对 `r − r_target` 做无权重 MSE，否则会额外改变各样本的损失权重。零残差时最终预测严格等于 Last。

## 评估与记录

每组独立配置、日志、checkpoint 和输出目录。GPU 顺序运行分类组、残差组，batch 均为 64。训练和验证保存总 loss、回归 MSE、最终预测 RMSE；分类组另存 BCE、混淆矩阵、变化比例、准确率/precision/recall。最佳模型的 val/test 导出另存 `best_model_*_last_diagnostics.json`，包含变化、不变、无历史三类上的模型/Last RMSE，便于区分整体收益与门控效果。

同一测试查询集上统一计算 pooled/macro nRMSE、原始单位 RMSE/MAE、逐设备分数；对照 B pooled nRMSE=0.5583548889 和 Last=0.4846763302。

- `original/`：完整 B 源码、配置快照。
- `configs/classification_gate.yml`、`configs/last_residual.yml`：两组配置。
- `logs/run_status.json`：启动后实时进度，第二组先显示 queued。
- `checks/preflight.json`：数据/源码 SHA、实际 batch64 GPU 前向/反向验证（0 次优化更新）、控制变量核对。
- `logs/tests.log`：行为测试。
- `output/<实验名>/training_history.json`：每 epoch 结果。

注意：分类组总 loss 包含 BCE，不可直接与 B 的纯 MSE val loss 比大小；横向比较 `val_rmse` 和单列的 `val_regression_mse`。
