# hh103 诊断收尾（自动写入）

valid_tokens single: pooled 0.7334 macro 0.7498 | const 0.6474/0.6516 | last_context 0.4839/0.4970 | epochs 20 best 14 | steps 319 x 20 = 6380 | delta_vs_all_tokens pooled -0.0196

Gate 1（赢过逐设备常数）: False

## 时间编码
all_tokens 把 padding 时间算进尺度。示意：真实间隔 3600 秒时，all_tokens 尺度 1003600、相对特征 -0.0036；valid_tokens 尺度 3600、相对特征 -1.0。旧 checkpoint 的 model_config 是 all_tokens。本次只改这一项。

## last-value 边界
旧 last-value 用 time<=anchor，16.0% 的查询把锚点事件算进历史。改成 time<anchor 后，last-value pooled 从 0.478 变为 0.484。模型仍然每一档都输。历史缺失 4.0%；LS008 缺失 49.3%（训练 711 条），单独训 nRMSE 1.291，常数 0.715。

## 冻结 LOO 校准（源 val 前 70% 拟合，后 30% 选择，六月测试不参与选择）
选择块：常数校准 pooled 1.049，条件校准 1.061。选择块更支持常数校准，不支持条件校准。
六月测试仅作一次冻结应用：raw 0.831/0.850，常数 α=0.616 → 0.625/0.643，条件校准 0.565/0.584。条件校准在测试上更好，但选择块没有选它，不能当成已验证的提升。

## 产物
- /root/autodl-tmp/hh103_diag_20260925/output/single_hh103_valid_tokens
- /root/autodl-tmp/hh103_diag_20260925/diagnosis.json
- /root/autodl-tmp/hh103_diag_20260925/calibration.json
- /root/autodl-tmp/hh103_diag_20260925/snapshot/manifest.txt
