# Joint hh101-hh105 Time M2M Summary

Generated: 2026-07-08 18:11:08 CST

## Setup

- Houses: hh101, hh102, hh103, hh104, hh105
- Task: joint multi-house training, per-sample single-house M2M prediction
- Model comparison: E3a vs MAHV
- Protocol: 6h history -> 30min future, query_per_device_cap=4, event_order=time, seed=2
- Device criterion: all_splits_present LS devices, 84 selected query/context sensors
- Output metric below: pooled normalized test RMSE from best checkpoint predictions

## Overall

| model | status | epochs | best_epoch | best_val_rmse | final_val_rmse | test_norm_rmse | test_norm_mae | test_raw_rmse | n_test |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E3a | early_stopped |  |  | 0.9593 | 1.0655 | 0.9895 | 0.6987 | 10.6944 | 7870881 |
| MAHV | early_stopped |  |  | 0.9371 | 0.9845 | 0.9210 | 0.6557 | 10.3124 | 7870881 |

Best pooled normalized test RMSE: **MAHV** (0.9210).

## Per-House Test Normalized RMSE

| house | MAHV_norm_rmse | MAHV_raw_rmse | MAHV_n | E3a_norm_rmse | E3a_raw_rmse | E3a_n |
| --- | --- | --- | --- | --- | --- | --- |
| hh101 | 0.7872 | 11.3786 | 1757892 | 0.7734 | 11.0251 | 1757892 |
| hh102 | 1.2688 | 10.6905 | 1614793 | 1.3768 | 10.9708 | 1614793 |
| hh103 | 0.4938 | 7.2203 | 456719 | 0.5639 | 8.4160 | 456719 |
| hh104 | 0.8373 | 10.2890 | 2632984 | 0.8660 | 10.2519 | 2632984 |
| hh105 | 0.8551 | 9.3195 | 1408493 | 1.0230 | 11.4011 | 1408493 |

## Top Per-Device Gaps

Positive gap means E3a is better; negative gap means MAHV is better.

| device_name | E3a_norm_rmse | MAHV_norm_rmse | MAHV_minus_E3a |
| --- | --- | --- | --- |
| hh102:LS002 | 1.8621 | 1.3783 | -0.4838 |
| hh102:LS020 | 0.7185 | 1.1091 | 0.3906 |
| hh102:LS001 | 1.2895 | 0.9057 | -0.3838 |
| hh102:LS011 | 1.9394 | 1.5660 | -0.3734 |
| hh105:LS008 | 0.6712 | 1.0311 | 0.3598 |
| hh104:LS010 | 0.7819 | 1.1380 | 0.3561 |
| hh102:LS009 | 2.0735 | 2.4023 | 0.3288 |
| hh102:LS006 | 1.7426 | 1.4243 | -0.3183 |
| hh105:LS019 | 1.0835 | 0.7869 | -0.2966 |
| hh105:LS017 | 1.0099 | 0.7525 | -0.2573 |
| hh102:LS010 | 1.7120 | 1.4678 | -0.2443 |
| hh105:LS012 | 1.2527 | 1.0094 | -0.2433 |
| hh104:LS021 | 0.7458 | 0.5064 | -0.2394 |
| hh102:LS003 | 1.3979 | 1.1638 | -0.2341 |
| hh105:LS004 | 1.0866 | 0.8545 | -0.2321 |
| hh104:LS025 | 0.7098 | 0.4790 | -0.2308 |
| hh102:LS024 | 1.2970 | 1.0668 | -0.2302 |
| hh105:LS018 | 1.0408 | 0.8206 | -0.2201 |
| hh105:LS014 | 1.1672 | 0.9494 | -0.2178 |
| hh105:LS006 | 1.0226 | 0.8114 | -0.2112 |

## Files

- MAHV run: `/root/Smart-Home-Assistant-pushu/Two-tower/output/exp_joint_hh101_105_m2m_mahv_cap4_time_20120720_20130725/joint_hh101_105_time_MAHV_cap4_seed2`
- MAHV log: `/root/Smart-Home-Assistant-pushu/Two-tower/output/exp_joint_hh101_105_m2m_mahv_cap4_time_20120720_20130725/logs/joint_hh101_105_time_MAHV_cap4_seed2.log`
- E3a run: `/root/Smart-Home-Assistant-pushu/Two-tower/output/exp_joint_hh101_105_m2m_e3a_cap4_time_20120720_20130725/joint_hh101_105_time_E3a_cap4_seed2`
- E3a log: `/root/Smart-Home-Assistant-pushu/Two-tower/output/exp_joint_hh101_105_m2m_e3a_cap4_time_20120720_20130725/logs/joint_hh101_105_time_E3a_cap4_seed2.log`
