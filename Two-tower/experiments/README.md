# experiments/

服务器 `/root/autodl-tmp/` 上各实验目录的精简镜像：README、配置、`experiment_record.json`、指标 JSON、测试、工具脚本、`implementation.patch`（相对该实验 `original/` 的代码 diff）和小体积分析图表。
不含训练输出、checkpoint、日志、逐 Query 预测 CSV 和各实验自带的完整 `src/` 快照；最新代码统一在 `../src/`。

总览见 `../EXPERIMENT_SUMMARY_20260923_20261011.md`。

| 目录 | 日期 | 内容 |
|---|---|---|
| `smart_home_nightly_20260923` | 09-23 | 迁移后严格 LOO 基线、G3 pilot 协议 |
| `hh103_diag_20260925` | 09-25 | valid_tokens 时间编码、Last 边界、冻结校准诊断 |
| `g3_discriminator_test_audit_20260928` | 09-28 | 冻结判别器在 hh103 上的审计 |
| `hh103_per_device_train_norm_20261003` | 10-03 | 固定训练期逐设备标准化 |
| `g3_full_parameter_20261004` | 10-04 | G3 全参数后训练 vs 纯 MSE 继续训练 |
| `hh103_inverse_affine_20261005` | 10-05 | TimeMixer 内部反归一化修正 |
| `hh103_norm_ablation_20261009` | 10-09 | 内部归一化旁路 / 样本内逐设备归一化（B） |
| `hh103_b_round2_20261010` | 10-10 | 分类门控、Last 残差，以及门控 vs B、按房间验证分析 |
| `hh103_separate_gate_expert_20261011` | 10-11 | 独立的 gate_only / change_only |
| `joint_denoiser_20261216` | 12-16 | 单序列去噪器：改动说明、合成数据检查、64 个真实窗口的过拟合检查和数据统计；第 3 步小数据训练的实验卡（12-17 起草，12-18 启动并跑完，四个臂的结局都是"平"）、同批基线和排队脚本（不是服务器镜像，直接在仓库里写） |
