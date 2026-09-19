# TSLib hh105 S2S Baseline Summary

- Task: per-device next-event forecasting, 32 target events -> next 4 target events.
- Data: hh105, 2012-07-20 to 2013-07-25, fixed train/val/test splits.
- Normalization: per-device train statistics.
- Seed: 2.

## Aggregate Results

| model | params | devices | macro norm RMSE | pooled norm RMSE | pooled norm MAE | W/T/L vs Last | W/T/L vs official TimeMixer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Last | 0 | 15 | 0.6863 | 0.6705 | 0.3977 | - | 0/0/15 |
| DLinear | 264 | 15 | 0.6540 | 0.6452 | 0.3947 | 15/0/0 | 10/0/5 |
| TSMixer | 8,902 | 15 | 0.6466 | 0.6383 | 0.3943 | 15/0/0 | 13/0/2 |
| PatchTST | 69,636 | 15 | 0.6600 | 0.6509 | 0.4043 | 14/0/1 | 6/0/9 |
| TimesNet | 9,375,525 | 15 | 0.6673 | 0.6578 | 0.4064 | 14/0/1 | 4/0/11 |
| TimeMixer | 40,313 | 15 | 0.6610 | 0.6519 | 0.4008 | 15/0/0 | - |
| TimeMixer-CT | 132,220 | 15 | 0.9721 | 0.9743 | 0.7213 | 1/0/14 | 0/0/15 |

## Raw-Scale Aggregate Results

| model | macro raw RMSE | pooled raw RMSE | macro raw MAE | pooled raw MAE | points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last | 6.6806 | 7.2869 | 4.0512 | 4.1830 | 155280 |
| DLinear | 6.4109 | 7.0535 | 4.0194 | 4.1618 | 155280 |
| TSMixer | 6.3435 | 6.9821 | 4.0109 | 4.1763 | 155280 |
| PatchTST | 6.4692 | 7.1172 | 4.1128 | 4.2671 | 155280 |
| TimesNet | 6.5438 | 7.1953 | 4.1429 | 4.2900 | 155280 |
| TimeMixer | 6.4847 | 7.1366 | 4.0833 | 4.2314 | 155280 |
| TimeMixer-CT | 9.7232 | 10.8274 | 7.4574 | 7.7444 | 155280 |

## Status

- Complete learned models: 6/6.
- Target/timestamp alignment validated for 15/15 devices with completed predictions.
- Per-device CSV: `/root/autodl-tmp/moved_from_system_20260706/Smart-Home-Assistant-pushu/Two-tower/output/exp_tslib_hh105_s2s_20120720_20130725/full_seed2_results.csv`
- Aggregate JSON: `/root/autodl-tmp/moved_from_system_20260706/Smart-Home-Assistant-pushu/Two-tower/output/exp_tslib_hh105_s2s_20120720_20130725/full_seed2_aggregate.json`
- E3a/MAHV rows should only be merged after confirming identical target rows and split hashes.
