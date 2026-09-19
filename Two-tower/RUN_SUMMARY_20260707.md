# M2M Run Summary - 2026-07-07

本文总结最近两天围绕 `2012-07-20 ~ 2013-07-25` CASAS LS 数据的 M2M 训练。
指标默认使用 `test pooled normalized RMSE`，越低越好；raw RMSE 仅作直观参考。

## 当前运行状态

```text
There is a screen on:
	154457.m2m_cap4_order	(07/07/26 10:09:02)	(Detached)
1 Socket in /run/screen/S-root.
```

GPU 当前：`93, 3091, 32760, 60, 204.77`，字段依次是 `util%, mem_used MiB, mem_total MiB, temp C, power W`。

## 实验批次概览

| 批次 | 目录 | 内容 | 状态 |
| --- | --- | --- | --- |
| cap1 E3a/MAH | `exp_5house_m2m_e3a_mah_20120720_20130725` | 5 house × E3a/MAH，`query_per_device_cap=1` | 完成 10/10 |
| cap1 MAHV | `exp_5house_m2m_mahv_20120720_20130725` | 5 house × MAHV，value-aware MAH 补跑 | 完成 5/5 |
| cap4/order ablation | `exp_6house_m2m_cap4_order_ablation_20120720_20130725` | 6 house × {time, block} × {E3a, MAH, MAHV}，`query_per_device_cap=4` | 完成 8/36，进行中 2/36，未开始 26/36 |

## 1. cap1 五房 E3a / MAH / MAHV

设置：单房 M2M；6h history -> 30min future；`query_per_device_cap=1`；seed2。

| house | E3a | MAH | MAHV | best |
| --- | --- | --- | --- | --- |
| hh101 | 0.6134 | 0.6606 | 0.6570 | E3a |
| hh102 | 1.1504 | 1.1109 | 1.1346 | MAH |
| hh104 | 0.9065 | 0.7347 | 0.7097 | MAHV |
| hh105 | 0.6798 | 0.6445 | 0.6430 | MAHV |
| hh106 | 0.6596 | 0.7227 | 0.7101 | E3a |

模型平均：

| model | mean pooled norm RMSE | mean raw RMSE | runs |
| --- | --- | --- | --- |
| E3a | 0.8019 | 8.0534 | 5 |
| MAH | 0.7747 | 8.6507 | 5 |
| MAHV | 0.7709 | 8.5887 | 5 |

结论：MAHV 平均略好于 MAH，但提升很小；E3a 仍在 `hh101` 与 `hh106` 最优。

## 2. cap4 + order ablation

设置：`query_per_device_cap=4`；每个设备未来 30min 最多预测 4 个事件；比较 `time` 与 `device_block` token 排列；模型为 E3a/MAH/MAHV。

已完成 run 耗时：平均 `85.1` 分钟，中位 `82.1` 分钟，范围 `68.7-115.2` 分钟。

### 2.1 已完成结果

| house | order | E3a | MAH | MAHV | best |
| --- | --- | --- | --- | --- | --- |
| hh101 | block | 0.6418 | 0.6750 | 0.6781 | E3a |
| hh101 | time | 0.8481 | 0.7923 | 0.7745 | MAHV |
| hh102 | time | 1.3889 | 1.2748 |  | MAH |

明细：

| house | order | model | pooled norm | macro norm | raw RMSE | epochs@best | minutes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hh101 | block | E3a | 0.6418 | 0.6190 | 9.4356 | 11@1 | 69.3 |
| hh101 | block | MAH | 0.6750 | 0.6356 | 10.1317 | 18@8 | 115.2 |
| hh101 | block | MAHV | 0.6781 | 0.6379 | 10.1692 | 16@6 | 103.6 |
| hh101 | time | E3a | 0.8481 | 0.8054 | 11.9639 | 11@1 | 68.7 |
| hh101 | time | MAH | 0.7923 | 0.7550 | 11.5256 | 12@2 | 76.1 |
| hh101 | time | MAHV | 0.7745 | 0.7381 | 11.2384 | 13@3 | 82.9 |
| hh102 | time | E3a | 1.3889 | 1.3226 | 10.5780 | 13@3 | 81.3 |
| hh102 | time | MAH | 1.2748 | 1.2691 | 10.7495 | 13@3 | 84.1 |

### 2.2 进行中 / 未开始

进行中：

- `hh102_time_MAHV_cap4_seed2`: Epoch 13, batch 6670/6678, ETA 0:00:00
- `hh102_block_E3a_cap4_seed2`: Epoch 12, batch 4160/6678, ETA 0:02:13

未开始数量：`26`。前几个未开始 run：

- `hh102_block_MAH_cap4_seed2`
- `hh102_block_MAHV_cap4_seed2`
- `hh103_time_E3a_cap4_seed2`
- `hh103_time_MAH_cap4_seed2`
- `hh103_time_MAHV_cap4_seed2`
- `hh103_block_E3a_cap4_seed2`
- `hh103_block_MAH_cap4_seed2`
- `hh103_block_MAHV_cap4_seed2`
- `hh104_time_E3a_cap4_seed2`
- `hh104_time_MAH_cap4_seed2`
- `hh104_time_MAHV_cap4_seed2`
- `hh104_block_E3a_cap4_seed2`
- ... 另有 14 个

## 3. 当前判断

- `cap1` 结果显示 MAH/MAHV 平均优于 E3a，但不是全胜；`hh101/hh106` 上 E3a 更稳。
- `MAHV` 的 value-aware attention 有小幅平均收益，但目前不是决定性改进。
- `cap4/order` 早期结果显示 token 排列影响很大：在 `hh101` 上 `device_block` 明显优于 `time`。
- 当前还不建议启动多房联合训练；应等 `cap4/order` 完成后先决定统一协议。

## 4. 后续待做清单状态

| 任务 | 状态 |
| --- | --- |
| 补 seed1/seed3 | 未开始；当前主表仍是 seed2 |
| hh103 low-device stress | cap4/order 队列包含 hh103，但尚未跑到；未形成结果 |
| 缺设备/不完整设备 controlled experiment | 部分触及：cap4/order 使用 expanded usable set；strict vs expanded 受控对照未跑 |
| query protocol 消融 | 进行中：cap4/order；未跑 first/random/linspace 与 1h future |
| 多房联合训练 | 未开始；建议等 cap4/order 完成后再做 |
| baseline | 未开始：persistence/EMA、LOCF+DLinear/PatchTST、GRU-D/mTAN/SeFT |

## 5. 主要路径

- cap1 E3a/MAH: `/root/Smart-Home-Assistant-pushu/Two-tower/output/exp_5house_m2m_e3a_mah_20120720_20130725`
- cap1 MAHV: `/root/Smart-Home-Assistant-pushu/Two-tower/output/exp_5house_m2m_mahv_20120720_20130725`
- cap4/order: `/root/Smart-Home-Assistant-pushu/Two-tower/output/exp_6house_m2m_cap4_order_ablation_20120720_20130725`
