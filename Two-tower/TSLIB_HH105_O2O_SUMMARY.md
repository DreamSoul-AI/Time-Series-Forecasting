# hh105 O2O Baseline Summary (seed=2)

## Scope

- Dataset: hh105 full-precision events, 2012-07-20 to 2013-07-25.
- Devices: 15 LS devices: LS001, LS002, LS003, LS004, LS005, LS006, LS007,
  LS008, LS010, LS012, LS014, LS015, LS017, LS018, and LS019.
- Task: per-device one-to-one event forecasting. Each run predicts one device
  independently.
- Input: all events of the target device in the previous 6 hours.
- Output: all events of the same device in the next 30 minutes.
- Event order: global time order. Context and query are uncapped, then padded to
  the per-device observed maximum lengths.
- Normalization: per-device statistics computed from the train split.
- Objective: L1/MAE; checkpoint selection: validation RMSE.
- Training: batch size 64, seed 2, at most 20 epochs, patience 10, StepLR
  (`step_size=10`, `gamma=0.1`).
- Runs: 6 trainable models x 15 devices = 90 runs. Last has no training.

The five TSLib learning rates were transferred from the earlier hh105 32-to-4
validation selection; they were not tuned on this O2O test set. TimeMixer-CT
uses its existing control configuration (`lr=8e-6`, `weight_decay=0.05`).

## Run Status

- Completed: 90/90
- Failed: 0
- Wall time: 2026-07-10 20:28 to 2026-07-12 01:11 CST, about 28 h 43 min
- Parallelism: 2 runs on one GPU
- Test points per model: 2,156,598
- `screen` session has exited and the GPU is idle.

All six learned models have identical test-point counts for every device. The
Last baseline was recomputed from the same dataset anchors and produced exactly
the same per-device point counts. When a legal sample has no target-device event
in its 6-hour context, Last uses the normalized train mean (zero); this affects
16,218/2,156,598 points (0.75%).

## Aggregate Results

Lower is better. Pooled metrics weight every prediction point equally; macro
nRMSE gives every device equal weight. Raw pooled metrics are reported for
completeness, but normalized metrics are the primary cross-device comparison.

| Model | Pooled nRMSE | Macro nRMSE | Pooled nMAE | Raw pooled RMSE | Devices beating Last | Mean best epoch |
|---|---:|---:|---:|---:|---:|---:|
| **DLinear** | **0.814033** | **0.806173** | **0.534117** | **8.920017** | **14/15** | 2.53 |
| PatchTST | 0.825555 | 0.814448 | 0.558253 | 9.046819 | 12/15 | 1.80 |
| Last | 0.857985 | 0.845859 | 0.555179 | 9.347363 | - | - |
| TimeMixer official | 0.896719 | 0.877055 | 0.606298 | 9.878861 | 4/15 | 1.20 |
| TimesNet | 0.901377 | 0.891807 | 0.611523 | 9.924221 | 5/15 | 3.33 |
| TSMixer | 0.907923 | 0.896831 | 0.599494 | 10.020020 | 6/15 | 1.53 |
| TimeMixer-CT | 1.164189 | 1.109062 | 0.889420 | 13.078758 | 1/15 | 4.93 |

DLinear improves pooled nRMSE by 5.1% over Last, 9.2% over official TimeMixer,
and 30.1% over the current TimeMixer-CT control. PatchTST improves pooled nRMSE
by 3.8% over Last.

## Per-Device nRMSE

| Device | Last | DLinear | PatchTST | TSMixer | TimesNet | TimeMixer official | TimeMixer-CT | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| LS001 | 0.6707 | 0.6359 | 0.6357 | 0.6387 | 0.6450 | **0.6312** | 0.7811 | TimeMixer official |
| LS002 | 0.9049 | **0.8217** | 0.8301 | 0.8532 | 0.8800 | 0.8227 | 0.9611 | DLinear |
| LS003 | 0.9694 | **0.9303** | 0.9402 | 1.0050 | 1.0251 | 1.0138 | 1.1325 | DLinear |
| LS004 | 0.9123 | **0.8578** | 0.8945 | 0.9175 | 1.0208 | 1.0010 | 1.2306 | DLinear |
| LS005 | 0.8487 | **0.8029** | 0.8777 | 0.9603 | 0.9719 | 0.9038 | 1.0579 | DLinear |
| LS006 | 0.8299 | 0.7749 | **0.7737** | 0.8421 | 0.8677 | 0.8939 | 1.1717 | PatchTST |
| LS007 | 0.8372 | **0.7625** | 0.7691 | 0.7939 | 0.7950 | 0.8607 | 1.1069 | DLinear |
| LS008 | 0.7072 | **0.6132** | 0.6148 | 0.6641 | 0.7083 | 0.6503 | 0.6412 | DLinear |
| LS010 | 0.7901 | 0.7351 | **0.7332** | 0.7692 | 0.7791 | 0.7933 | 0.9191 | PatchTST |
| LS012 | **0.8499** | 1.0138 | 0.8924 | 1.3898 | 0.9844 | 0.9460 | 1.3656 | Last |
| LS014 | 0.8224 | 0.8089 | **0.7999** | 0.8771 | 0.9262 | 0.9033 | 1.2641 | PatchTST |
| LS015 | 0.8920 | **0.8445** | 0.8697 | 0.9858 | 0.9874 | 0.9882 | 1.3724 | DLinear |
| LS017 | 0.8982 | **0.8693** | 0.8777 | 0.9743 | 0.9721 | 0.9489 | 1.2007 | DLinear |
| LS018 | 0.8888 | **0.8545** | 0.9230 | 0.9939 | 0.9938 | 0.9340 | 1.2851 | DLinear |
| LS019 | 0.8662 | **0.7673** | 0.7851 | 0.7877 | 0.8203 | 0.8647 | 1.1459 | DLinear |

Overall per-device winners are DLinear on 10 devices, PatchTST on 3, official
TimeMixer on 1, and Last on 1.

## Interpretation

1. DLinear is the strongest baseline for this protocol. The short 30-minute,
   single-device task is dominated by local level and trend, so a low-capacity
   linear model generalizes better than the larger temporal models.
2. Model ranking is protocol-dependent. TSMixer led the fixed 32-to-4 task, but
   DLinear leads this variable-length 6-hour-to-30-minute O2O task. Metrics from
   the two protocols must not be placed in the same table as interchangeable
   results.
3. Early best epochs are real validation behavior, not interrupted training.
   For example, training loss continues to improve while validation RMSE rises.
   Best epoch is 1 on 8-12 of 15 devices for most TSLib models, indicating rapid
   overfitting and/or train-validation distribution shift.
4. The TimeMixer-CT result is not a fair final architecture verdict. Its
   hyperparameters were inherited from a different 32-to-4 task, and it beats
   Last on only LS008. It needs O2O-specific validation tuning before being used
   as a paper-level comparison.
5. LS012 is the main stress case: Last is best and several trained models regress
   substantially. It should be audited for temporal drift, value distribution
   changes, and context/query length regimes.

## Recommended Next Runs

1. Promote DLinear and PatchTST as the two O2O baselines worth retaining.
2. Tune O2O hyperparameters on predeclared high/mid/low-frequency devices using
   validation only, especially lower capacity/dropout and learning rate. Do not
   tune per device.
3. Audit LS012 before interpreting aggregate architecture effects.
4. Run E3a and MAHV under this exact O2O protocol, then compare their improvement
   relative to the same backbone and to DLinear/Last.
5. After model selection, add seeds 1 and 3 for DLinear, PatchTST, official
   TimeMixer, TimeMixer-CT, and MAHV rather than spending seeds on all weak models.

## Artifacts

- Experiment root: `output/exp_tslib_hh105_o2o_uncapped_full_precision_20120720_20130725`
- Formal run outputs: `.../full/<run_name>/`
- Run manifest: `.../full_manifest.csv`
- Driver log: `.../logs/full_driver.log`

