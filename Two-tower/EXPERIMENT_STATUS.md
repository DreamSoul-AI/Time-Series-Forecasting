# Experiment Status

Last updated: 2026-07-10

This document is the current state anchor for the CASAS smart-home forecasting experiments. It is meant to keep the project stable when the chat context gets long or compressed.

## Current Scope

- Data window: `2012-07-20 ~ 2013-07-25`.
- Main data source: CASAS `hh101-hh106` LS event streams prepared under `/root/autodl-tmp/casas_hh_ls_20120720_20130725/splits`.
- Main task: event-query forecasting.
- Main protocol for recent M2M runs:
  - `history_window_sec=21600` (`6h`)
  - `query_span_sec=1800` (`30min`)
  - `context_per_device_cap=32`
  - `query_per_device_cap=4`
  - `per_device_event_order=time`
  - `value_normalization=per_device`
  - `seed=2`
- Current running jobs: none at last check (`screen -ls` reported no sockets).

## Data Decisions

- `hh103` has only 9 LS devices, below the earlier `>=10 LS` main-table criterion. Use it as low-device stress, not as the first-version main single-house table.
- The first single-house main set used complete/all-splits-present LS devices.
- For joint-house runs, the current clean setting is `hh101-hh105` including `hh103`, excluding `hh106`, because the contiguous naming looks natural and avoids making the exclusion look hand-picked.
- Joint-house training means concatenating samples from multiple houses. Each sample is still constructed inside one house; devices from different houses are not mixed inside one context/query sample.

## Key Findings

1. MAH/MAHV is currently the most reliable modeling direction.
   - On hh105 M2M `cap4/time`, TimeMixer+MAH and TimeMixer+MAHV are close and clearly better than E3a.
   - MAHV is only slightly better than MAH, so the value-aware change is useful but not yet a decisive standalone story.

2. The `last` baseline is very strong.
   - On hh105 M2M, a same-device last-value baseline is around `0.7588` pooled normalized RMSE.
   - This is better than TimeMixer+MAH/MAHV on the current run.
   - For paper tables, `last` must be included everywhere. The current last calculation skipped points without same-device history (`n=1,392,859` vs model `n=1,408,493`), so the final paper baseline should use a fixed fallback rule and identical mask.

3. TFMixer does not currently beat TimeMixer as a backbone.
   - hh105 M2M `cap4/time`: TimeMixer+MAHV `0.8344`, TFMixer+MAHV `0.8385`.
   - TFMixer is worth reporting as a backbone exploration, but not as the mainline.

4. mTAN direct is not competitive.
   - mTAN direct is better than pure TFMixer direct on S2S, but still loses to last.
   - On hh105 M2M, mTAN direct is much worse than TimeMixer+MAH/MAHV.
   - The useful next test is not more mTAN direct; it is `mTAN encoder + MAHV decoder`.

5. The likely research framing is not "we found a better generic backbone".
   - The stronger framing is: smart-home event forecasting needs query-aware, multi-device relationship modeling under irregular event streams and strong persistence baselines.

## Completed Results

### cap1 Five-House Single-House M2M

Setting: single-house M2M, 6h history -> 30min future, `query_per_device_cap=1`, seed2.

| model | mean pooled norm RMSE | mean raw RMSE | runs |
| --- | ---: | ---: | ---: |
| E3a | 0.8019 | 8.0534 | 5 |
| MAH | 0.7747 | 8.6507 | 5 |
| MAHV | 0.7709 | 8.5887 | 5 |

Main read: MAH/MAHV are slightly better on average, but not universal winners. E3a was still best on `hh101` and `hh106`.

Source: [RUN_SUMMARY_20260707.md](/root/Smart-Home-Assistant-pushu/Two-tower/RUN_SUMMARY_20260707.md)

### hh105 M2M cap4/time Backbone and Decoder Comparison

Metric: test pooled normalized RMSE, lower is better.

| model | status | best epoch | test raw RMSE | test pooled norm RMSE | test macro norm RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| last baseline | ad hoc eval | - | - | 0.7588 | - |
| TimeMixer + MAHV | early_stopped | 5 | 9.0018 | 0.8344 | 0.8391 |
| TimeMixer + MAH | early_stopped | 4 | 9.0904 | 0.8355 | 0.8359 |
| TFMixer + MAHV | completed | 14 | 9.1657 | 0.8385 | 0.8360 |
| mTAN direct | early_stopped | 2 | 12.0000 | 1.0781 | 1.0411 |
| TimeMixer + E3a | early_stopped | 1 | 14.2303 | 1.2914 | 1.2577 |
| TFMixer + E3a | early_stopped | 1 | 14.4505 | 1.3052 | 1.2669 |

Main read:

- MAH/MAHV are the best learned models in this group.
- TFMixer+MAHV is close to TimeMixer+MAHV but not better.
- mTAN direct is stronger than E3a but too weak to be a main result.
- `last` remains the hardest baseline.

Important files:

- mTAN M2M config: [config_mtan_hh105_m2m_cap4_time_seed2.yml](/root/Smart-Home-Assistant-pushu/Two-tower/config_mtan_hh105_m2m_cap4_time_seed2.yml)
- mTAN M2M summary: `/root/autodl-tmp/mtan_hh105_m2m_20260709/output/hh105_mtan_direct_m2m_cap4_time_seed2/training_summary.json`
- mTAN M2M predictions: `/root/autodl-tmp/mtan_hh105_m2m_20260709/output/hh105_mtan_direct_m2m_cap4_time_seed2/best_model_test_predictions.csv`
- TimeMixer/TFMixer M2M outputs live under `/root/Smart-Home-Assistant-pushu/Two-tower/output`.

### hh105 Single-to-Single Backbone Direct Tests

Setting: hh105, per-device S2S, target device history only, `hist_events=32 -> pred_events=4`, seed2.

| model | mean test norm RMSE | pooled test norm RMSE | wins vs last |
| --- | ---: | ---: | ---: |
| mTAN direct | 0.8075 | 0.7681 | 2/15 |
| TFMixer direct | 1.0430 | 1.0788 | 1/15 |
| last baseline | 0.6863 | 0.6705 | - |

Main read:

- mTAN direct beats TFMixer direct on 12/15 devices.
- Both direct backbones still lose to last overall.
- This supports the view that the decoder/query-conditioning matters more than just swapping the encoder.

Sources:

- mTAN S2S: `/root/autodl-tmp/mtan_hh105_s2s_20260709/RESULT_SUMMARY.md`
- TFMixer S2S: `/root/autodl-tmp/tfmixer_hh105_s2s_20260709/RESULT_SUMMARY.md`

### Joint hh101-hh105 M2M

Setting: joint multi-house training, per-sample single-house M2M, `cap4/time`, seed2. Houses: `hh101, hh102, hh103, hh104, hh105`.

| model | best val RMSE | test norm RMSE | test raw RMSE | n_test |
| --- | ---: | ---: | ---: | ---: |
| E3a | 0.9593 | 0.9895 | 10.6944 | 7,870,881 |
| MAHV | 0.9371 | 0.9210 | 10.3124 | 7,870,881 |

Per-house test normalized RMSE:

| house | MAHV | E3a |
| --- | ---: | ---: |
| hh101 | 0.7872 | 0.7734 |
| hh102 | 1.2688 | 1.3768 |
| hh103 | 0.4938 | 0.5639 |
| hh104 | 0.8373 | 0.8660 |
| hh105 | 0.8551 | 1.0230 |

Main read:

- Joint MAHV beats joint E3a overall.
- Joint MAHV improves over joint E3a on most houses, but not `hh101`.
- For `hh105`, joint MAHV `0.8551` is close to but worse than single-house TimeMixer+MAHV `0.8344`; joint training is not automatically better.

Source: [JOINT_HH101_105_TIME_SUMMARY_20260708.md](/root/Smart-Home-Assistant-pushu/Two-tower/JOINT_HH101_105_TIME_SUMMARY_20260708.md)

## Code and Config Changes This Week

- Added mTAN support in:
  - [dual_tower_model.py](/root/Smart-Home-Assistant-pushu/Two-tower/src/casas/dual_tower_model.py)
  - [train.py](/root/Smart-Home-Assistant-pushu/Two-tower/src/train.py)
- Added `context_backbone=mtan` and `prediction_mode=mtan_direct`.
- `mtan_direct` uses real `batch["query_time"]` and `batch["query_sensor"]`.
- Corrected mTAN reference grid to span each sample's valid context history start -> anchor time.
- Added hh105 mTAN M2M config and run script:
  - [config_mtan_hh105_m2m_cap4_time_seed2.yml](/root/Smart-Home-Assistant-pushu/Two-tower/config_mtan_hh105_m2m_cap4_time_seed2.yml)
  - [run_mtan_hh105_m2m_screen.sh](/root/Smart-Home-Assistant-pushu/Two-tower/run_mtan_hh105_m2m_screen.sh)

## Interpretation for Reporting

Suggested one-paragraph summary:

> This week we completed the data audit and established a consistent CASAS event-query M2M protocol over the 2012-2013 window. We compared E3a, MAH, MAHV, TFMixer, and mTAN variants. The most stable learned model is still TimeMixer+MAH/MAHV; simple backbone replacement with TFMixer does not improve results, and mTAN direct is not competitive. The main surprise is that a same-device last-value baseline is extremely strong, which changes the framing: the key question is whether query-aware multi-device modeling can add value beyond strong persistence, not whether a generic time-series backbone alone is better.

## Next Experiments

Priority order:

1. Standardize and rerun/report `last` baseline for all main tables.
   - Use the exact same test mask as model predictions.
   - Add fallback rule for no same-device history.
   - Report pooled, macro, per-device, and horizon buckets.

2. Keep TimeMixer+MAH/MAHV as the main learned baseline.
   - Consolidate single-house M2M tables.
   - Use `cap4/time` unless a final protocol ablation says otherwise.

3. Run one sanity test: `mTAN encoder + MAHV decoder`.
   - Motivation: mTAN direct may fail because the direct head is weak, not because mTAN encoding is useless.
   - Stop after hh105 M2M `cap4/time` if it does not approach TimeMixer+MAHV.

4. Finish query protocol checks only where they answer a paper question.
   - `query_per_device_cap=1/2/4`
   - `event_order=time vs device_block`
   - `future_span=30min vs 1h`

5. Add low-device and missing-device stress tests.
   - `hh103` low-device stress.
   - Strict-complete vs incomplete-device setting.
   - Test-time context device drop.

6. Foundation-model baseline scan.
   - GIFT-Eval is a benchmark, not a model.
   - Candidate families to examine for related work/baseline feasibility: Chronos, Moirai, TimesFM, Lag-Llama, Timer, TTM/TinyTimeMixer, Toto, Sundial.
   - Important caveat: most are regular-grid forecasting models, while this project is irregular event-query multi-device prediction.

## Do Not Forget

- Do not compare raw RMSE across devices/houses without normalized metrics.
- Do not claim mTAN is bad as a whole based only on `mTAN direct`; the fair next check is mTAN+MAHV.
- Do not present joint-house as "mixing devices across houses"; samples remain within-house.
- Do not omit `last`; it is currently the strongest baseline on hh105 M2M.
- Before starting any new run, verify `screen -ls`, output path, and whether `training_summary.json` already exists.
