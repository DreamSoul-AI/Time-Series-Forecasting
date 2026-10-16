# hh103 归一化消融（2026-10-09）

本轮为两个从头训练的 E3a 留出实验。用户已确认：保留训练期逐设备标准化，第二组额外使用当前样本 Context 内逐设备 mean/std。没有加入 last 残差，没有更改后训练设置或启动后训练。

| 组别 | 固定训练期逐设备标准化 | TimeMixer 内部标准化与 affine/逆变换 | 外部 per-sample、per-device 标准化 |
|---|---|---|---|
| `no_internal` | 保留 | 全部旁路 | 无 |
| `sample_device` | 保留 | 全部旁路 | 有 |

外部 per-sample 指模型外于 TimeMixer 的输入适配层。为了使历史编码和 MAHV 数值分支一致，它在 E3a 模型入口执行；不修改原始 Dataset 或标签。每次 forward 使用的统计量都是本次选取的 Context 有效事件，统计时排除 padding，不读取未来标签、不跨样本，不引入额外长历史。

## 第二组的统计与还原

1. 对已经过固定训练期标准化的 Context 数值，按 `(sample, device)` 分组。
2. 样本数至少为 2 时，计算均值和总体标准差（除以 N）。统计量不参与梯度计算。
3. 没有历史或只有一个观测：均值设为 0、尺度设为 1，保留原固定标准化单位。
4. 至少两个观测但方差为 0：减去均值，尺度设为 1。
5. 正标准差使用 `max(std, 1e-5)` 作数值保护；不是先给方差加 epsilon。统计使用 double 的两遍中心化计算，最终转回输入精度。
6. 归一化后的事件同时供历史 TimeMixer 和 MAHV 读数分支使用；之后才下采样，不在粗尺度重新归一化。
7. MAHV 最终预测按每个 Query 对应设备的 mean/std 还原，之后才进入原有 MSE、验证指标和导出流程。标签始终保留在固定训练期标准化单位。最后恢复原始单位仍使用原 Dataset 的固定逐设备统计量。

归一化和还原：`u = (x - sample_device_mean) / sample_device_std`；`prediction = model_output * query_device_std + query_device_mean`。

原 TimeMixer 固定槽位辅助头并非最终 E3a 预测；第二组返回该辅助值时用 `sample_normalized_timemixer_predicted_steps` 标明单位，训练和指标只使用还原后的 `prediction`。

## 保持不变的实验条件

- 基线代码：`/root/autodl-tmp/hh103_inverse_affine_20261005`；基线目录及输出不作改动。
- 5 个源房间训练、源房间验证、hh103 测试。hh103 的训练期历史仅用于它的固定设备尺度校准。
- 原数据文件、样本选择、6 小时历史、30 分钟查询、设备语义 embedding、valid_tokens 时间处理不变。
- E3a、batch 64、seed 2、Adam lr 8e-6、weight decay 0.05、StepLR(10, 0.1)、最多 20 epoch、patience 10。
- 从头训练；两组相同初始化，按源验证指标选 checkpoint；各自训练结束才做目标测试。
- 仅关闭读数 Normalize 模块及其 affine/denorm，不关闭网络其他层中的 LayerNorm。
- `non_norm` 原开关只关闭 affine，因此本轮使用新增显式 `timemixer_internal_normalization=false`。

## 实现与验证

- 新源码在本目录 `src/`，原源码快照在 `original/src/`。
- 原有文件只改 `src/model/timemixer.py`、`src/casas/dual_tower_model.py`、`src/train.py`；新增 `src/casas/sample_device_normalization.py`。
- 10 个行为测试：设备/样本隔离、总体方差、缺历史/单点/常数回退、padding、微小标准差、未来标签独立性、输入不被原地修改、查询逆变换梯度，以及真实 E3a/MAHV 小模型输出单位与反向传播。
- `tools/preflight_gpu.py` 核对输入文件哈希、数据配置和源码差异；每组用真实 batch=64 做一次 GPU 前向/反向（0 optimizer steps），核对相同初始化及实际 norm/denorm 恒等旁路，并审计完整目标测试集的回退数量和单位往返误差。

## 运行位置

服务器目录：`/root/autodl-tmp/hh103_norm_ablation_20261009`。

`run_experiments.py` 依次运行两组，第一组完成后自动开始第二组。单卡上一轮训练利用率约 97–99%，本轮先顺序执行，保持原 batch 与训练条件。启动器使用文件锁和禁止覆盖检查；在 SSH 断开后继续运行。

- 实时状态：`logs/run_status.json`
- 训练日志：`logs/no_internal.log`、`logs/sample_device.log`
- 输出：`output/no_internal/`、`output/sample_device/`
- 最终指标：各输出目录内 `offline_score.json`
- 验证记录：`checks/preflight.json`、`logs/tests.log`

这份文件说明实验定义；是否已启动、运行或完成，以 `logs/run_status.json` 及最终结果文件为准。

## 最终结果

两组均已完成，第二组于北京时间 2026-10-10 13:36:39 完成。

| 实验 | 完成 epoch / 最佳 epoch | 源验证 nRMSE | hh103 pooled nRMSE | hh103 macro nRMSE | 原始单位 MAE |
|---|---|---|---|---|---|
| no_internal | 20 / 10 | 1.07070475 | 0.56444607 | 0.57533082 | 5.30451186 |
| sample_device | 18 / 8 | 1.03744828 | 0.55835489 | 0.56256388 | 4.86457244 |

第二组在连续 10 个 epoch 未刷新验证 nRMSE 后正常早停。两组均使用源验证集选出的最佳 checkpoint，目标测试均为相同的 62,583 个 Query、8 台设备。两组训练与评估退出码均为 0。

本轮为 seed=2 单次对照；第二组 pooled nRMSE 略好于第一组，尚不能据此认定为稳定收益。历史相同协议 Last（缺历史用设备训练均值）pooled nRMSE 为 0.48467633，两组仍未超过 Last。
