"""Baselines and reference arms on the query subsets of step 3. Reads saved exports only; no model, no GPU.

Usage: python baselines.py <output_root of hh103_query_denoiser_20261101> <result.json>
All errors are in fixed train-z units. Window i of the thinned validation set is window 10*i of the full one."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, RESULT = Path(sys.argv[1]), Path(sys.argv[2])
ARMS = {'R1': ('R1_last_velocity/diag/test_steps10_samples20', 'R1_last_velocity/diag/val_steps1_samples20'),
        'R2': ('R2_last_x1/best_model_test', 'R2_last_x1/best_model_val'),
        'R5': ('R5_last_deterministic/best_model_test', 'R5_last_deterministic/best_model_val')}
RAW = {'B': 'R0_B_reference', 'last_residual': 'R0_last_residual'}
VAL_WINDOW_STRIDE, BATCH = 10, 64
stats = json.loads((ROOT / 'R5_last_deterministic/normalization.json').read_text())['per_device_train_stats']


def load(split):
    i = ('test', 'val').index(split)
    ref, pred = None, {}
    for arm, files in ARMS.items():
        d = pd.read_csv(ROOT / (files[i] + '_predictions.csv.gz'))
        if ref is None:
            ref = d
        for c in ('sample_id', 'query_slot', 'device_name', 'has_history'):
            np.testing.assert_array_equal(d[c].to_numpy(), ref[c].to_numpy())
        np.testing.assert_allclose(d.target_train_z, ref.target_train_z, rtol=0, atol=1e-5)
        pred[arm] = d.prediction_train_z.to_numpy(float)
    names = ref.device_name.to_numpy()
    mean, std = (np.array([stats[n][k] for n in names]) for k in (0, 1))
    for arm, folder in RAW.items():
        d = pd.read_csv(ROOT / folder / f'best_model_{split}_predictions.csv')
        np.testing.assert_array_equal(d.device_name.to_numpy(), names)
        np.testing.assert_allclose(d.label, ref.target_raw, rtol=0, atol=1e-3)
        pred[arm] = (d.prediction.to_numpy(float) - mean) / std
    return ref, pred


def score(ref, pred, keep):
    y, names = ref.target_train_z.to_numpy(float)[keep], ref.device_name.to_numpy()[keep]
    house = np.array([n.split(':')[0] for n in names])
    out = dict(windows=int(ref.sample_id[keep].nunique()), queries=int(keep.sum()), houses={}, models={})
    for h in sorted(set(house)):
        out['houses'][h] = dict(queries=int((house == h).sum()),
                                windows=int(ref.sample_id[keep][house == h].nunique()))
    rmse = {}
    for arm, p in pred.items():
        e = pd.DataFrame(dict(se=(p[keep] - y)**2, house=house, device=names))
        dev = np.sqrt(e.groupby('device').se.mean())
        hs = np.sqrt(e.groupby('house').se.mean())
        rmse[arm] = dev
        out['models'][arm] = dict(nrmse=float(np.sqrt(e.se.mean())), mae=float(np.abs(p[keep] - y).mean()),
                                  house_mean=float(hs.mean()), device_mean=float(dev.mean()),
                                  by_house={k: float(v) for k, v in hs.items()},
                                  devices_better_than_last=int((dev < rmse['Last']).sum()), devices=len(dev))
    return out


data = {s: load(s) for s in ('val', 'test')}
ref = data['val'][0]
y, last = ref.target_train_z.to_numpy(float), ref.last_train_z.to_numpy(float)
keep_share = float((last * y).sum() / (last * last).sum())  # 1 - beta, least squares on all source-house val queries
result = dict(shrinkage_keep_share=keep_share, subsets={})
for split, (ref, pred) in data.items():
    last = ref.last_train_z.to_numpy(float)
    pred = {'Last': last, 'device_mean': np.zeros(len(ref)), 'shrinkage': keep_share * last, **pred}
    window = ref.sample_id.to_numpy()
    if split == 'test':
        subsets = {'hh103_all': np.ones(len(ref), bool)}
    else:
        small = window % VAL_WINDOW_STRIDE == 0
        batch = window // VAL_WINDOW_STRIDE // BATCH
        subsets = {'val_all': np.ones(len(ref), bool), 'val_step3': small,
                   'val_step3_selection': small & (batch % 3 == 0), 'val_step3_crps': small & (batch % 10 == 0)}
    for name, keep in subsets.items():
        result['subsets'][name] = score(ref, pred, keep)
        r = result['subsets'][name]
        print(name, r['windows'], r['queries'], {h: v['queries'] for h, v in r['houses'].items()}, flush=True)
        print(pd.DataFrame({a: {k: m[k] for k in ('nrmse', 'mae', 'house_mean', 'device_mean',
              'devices_better_than_last', 'devices')} | m['by_house'] for a, m in r['models'].items()}).T.round(4).to_string())
print('keep_share', keep_share)
RESULT.write_text(json.dumps(result, indent=2) + '\n')
