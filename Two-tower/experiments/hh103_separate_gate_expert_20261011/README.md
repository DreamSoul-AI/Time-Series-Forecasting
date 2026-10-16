# 两个独立实验：B 基础上的分类与大变化回归

用户确认：两个模型均从头训练，分别保存、评估；本轮不自动组合预测。

| 项目 | gate_only：变化分类 | change_only：大变化回归 |
|---|---|---|
| 架构 | B 主干＋之前的分类头 | 原始 B 直接预测头 |
| 监督 | BCE，所有有同设备 Context 历史的有效 Query | MSE，仅大变化的有效 Query |
| 更新 | 共享主干＋分类头；无回归损失 | 预测模型的参与回归计算的参数 |
| 标签 | 原始单位 abs(y−last) > 0.5×设备训练期 std | 原来的 y，不改成 residual |
| 选 checkpoint | 源房间 val BCE 最小 | 源房间 val 大变化点 nRMSE 最小 |
| 输出 | 变化概率及分类指标 | 全量和大变化/小变化/无历史分组预测误差 |

分类概率以 0.5 分界。等于 0.5σ 的变化属于小变化。标签使用原始读数和固定训练期标准差，不能使用 sample std。last 来自模型实际能看到的 Context 中同一设备的最后观测。没有同设备历史的 Query 不参与这两个训练目标。完整 Context 保留，按 Query 掩码监督；整个 batch 没有监督点时跳过 optimizer.step，避免动量和 weight decay 引起更新。

## 保留 B 的设置

先用每设备训练期统计量标准化；关闭 TimeMixer 内部标准化；再按当前 Context 的逐设备统计量做 per-sample 标准化。样本内反归一化后，在固定训练期 z 空间计算回归 MSE。n<2 时样本内变换为恒等；常数窗口只中心化，std=1。目标房间 hh103 的训练段只用于历史统计校准，不参与参数训练。源房间 hh101/102/104/105/106 的训练与验证划分、hh103 测试划分不变。

seed=2，batch=64，Adam lr=8e-6、weight_decay=.05，StepLR 每10 epoch乘.1，最多20 epoch，patience=10，梯度裁剪1。

## 与上一版的区别

上一版是 MSE＋BCE 联合训练：BCE 本来就回传共享主干和分类头，MSE 回传共享主干和回归头。本次拆成两个独立实验；分类标签阈值由0.25σ改为0.5σ。

## 实现和启动

新增 src/train_separate.py 与 src/casas/separate_objectives.py。原模型、数据集和 B 标准化代码保持逐字节一致，original/ 留存原版本。不能用旧 src/train.py 启动，否则会走旧的联合训练逻辑。

launch.sh 会检查 GPU、配置和输入文件，完成实际 batch=64 的前向/反向预检（不更新参数），再顺序启动两个实验。若已有输出则拒绝覆盖。CPU 验证和两个实验的实际 batch=64 GPU 前向/反向检查均已通过。2026-10-11 北京时间约05:39开始分类模型正式训练，回归模型排队在分类模型完成后自动启动；两个模型均从头训练。

分类实验文件：output/gate_only/；回归实验：output/change_only/。各自保存 training_history.json、progress.json、最佳 checkpoint、val/test 指标与逐 Query 压缩 CSV。分类实验不把未训练回归头的输出当作预测结果。
