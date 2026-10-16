#!/usr/bin/env python3
"""Align last-value with the model context boundary and bin the existing hh103 runs.

Model context is events with time < anchor. The previous baseline used
searchsorted(..., side='right'), which includes an event at exactly anchor time.
Neither baseline sees events between anchor and the query.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/root/autodl-tmp/hh103_diag_20260925")
PRED = Path("/root/serverC_two_tower/output/exp_strict_hh103_tail_ctx_20260924")
TEST = Path("/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits_d30_tail/single_hh103_d30_test.csv")
TRAIN = Path("/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits_d30_tail/single_hh103_d30_train.csv")
WINDOW = 21600.0


def calendar_seconds(ts: pd.Series) -> np.ndarray:
    t = pd.to_datetime(ts, format="mixed")
    base = t.min()
    week = base.normalize() - pd.Timedelta(days=int(base.weekday()))
    return (t - week).dt.total_seconds().to_numpy(np.float64)


def nrmse(pred, y, std, mask):
    if mask.sum() == 0:
        return None
    return float(np.sqrt(np.mean(((pred[mask] - y[mask]) / std[mask]) ** 2)))


def main():
    ref = pd.read_csv(PRED / "single_hh103/best_model_test_predictions.csv")
    y = ref.label.to_numpy(np.float64)
    names = ref.device_name.astype(str).to_numpy()
    q = ref.query_time.to_numpy(np.float64)
    horizon = ref.horizon_sec.to_numpy(np.float64)
    anchor = q - horizon
    test = pd.read_csv(TEST)
    test["_t"] = calendar_seconds(test.ts)
    train = pd.read_csv(TRAIN)
    stats = train.groupby("d_name").d_value.agg(mean="mean", std=lambda s: float(s.std(ddof=0)), n="count")
    std = np.array([stats.loc[n, "std"] for n in names])
    mu = np.array([stats.loc[n, "mean"] for n in names])
    streams = {
        n: (g._t.to_numpy(np.float64), g.d_value.to_numpy(np.float64))
        for n, g in test.groupby("d_name", sort=False)
    }
    last_incl = np.empty(len(ref))  # time <= anchor (old)
    last_excl = np.empty(len(ref))  # time < anchor (model context)
    miss_excl = np.zeros(len(ref), dtype=bool)
    saw_anchor_event = np.zeros(len(ref), dtype=bool)
    for i, name in enumerate(names):
        times, values = streams[name]
        k_in = np.searchsorted(times, anchor[i], side="right") - 1
        if k_in >= 0 and 0 <= anchor[i] - times[k_in] <= WINDOW:
            last_incl[i] = values[k_in]
            if abs(times[k_in] - anchor[i]) < 1e-6:
                saw_anchor_event[i] = True
        else:
            last_incl[i] = mu[i]
        k_ex = np.searchsorted(times, anchor[i], side="left") - 1
        if k_ex >= 0 and 0 < anchor[i] - times[k_ex] <= WINDOW:
            last_excl[i] = values[k_ex]
        else:
            last_excl[i] = mu[i]
            miss_excl[i] = True

    models = {}
    for case in ("single_hh103", "joint_all6_hh103", "loo_hh103_semantic"):
        df = pd.read_csv(PRED / case / "best_model_test_predictions.csv")
        models[case] = df.prediction.to_numpy(np.float64)
    const = mu
    delta = np.abs(y - last_excl) / std
    bins = [(-1, 0, "delta=0"), (0, 0.1, "(0,0.1]"), (0.1, 0.25, "(0.1,0.25]"),
            (0.25, 0.5, "(0.25,0.5]"), (0.5, 1, "(0.5,1]"), (1, 2, "(1,2]"), (2, 99, ">2")]
    rows = []
    for lo, hi, name in bins:
        m = (delta == 0) if lo < 0 else (delta > lo) & (delta <= hi)
        row = {"bin": name, "share": float(m.mean()),
               "last_context": nrmse(last_excl, y, std, m),
               "last_inclusive": nrmse(last_incl, y, std, m),
               "const": nrmse(const, y, std, m)}
        for k, p in models.items():
            row[k] = nrmse(p, y, std, m)
        rows.append(row)
    allm = np.ones(len(y), dtype=bool)
    overall = {
        "last_context": nrmse(last_excl, y, std, allm),
        "last_inclusive": nrmse(last_incl, y, std, allm),
        "const": nrmse(const, y, std, allm),
        "anchor_event_included_by_old_last": float(saw_anchor_event.mean()),
        "history_missing_context": float(miss_excl.mean()),
    }
    for k, p in models.items():
        overall[k] = nrmse(p, y, std, allm)
        d = (p - last_excl) / std
        r = (y - last_excl) / std
        overall[k + "_corr"] = float(np.corrcoef(d, r)[0, 1])

    per = []
    for name in sorted(set(names)):
        m = names == name
        item = {
            "device": name,
            "n": int(m.sum()),
            "train_n": int(stats.loc[name, "n"]),
            "train_std": float(stats.loc[name, "std"]),
            "history_missing": float(miss_excl[m].mean()),
            "last_context": nrmse(last_excl, y, std, m),
            "const": nrmse(const, y, std, m),
        }
        for k, p in models.items():
            item[k] = nrmse(p, y, std, m)
        per.append(item)

    # padding scale check
    import torch
    from sys import path as sp
    sp.insert(0, "/root/serverC_two_tower/src")
    from casas.time_features import TimeFeatureConfig, TimeFeatureEncoder
    enc_all = TimeFeatureEncoder(TimeFeatureConfig(d_model=8, scale_mode="all_tokens", dropout=0.0))
    enc_val = TimeFeatureEncoder(TimeFeatureConfig(d_model=8, scale_mode="valid_tokens", dropout=0.0))
    enc_val.load_state_dict(enc_all.state_dict())
    ts = torch.zeros(1, 6)
    ts[0, 4:] = torch.tensor([1.0e6, 1.0e6 + 3600])
    mask = torch.tensor([[True, True, True, True, False, False]])
    anchor_t = torch.tensor([1.0e6 + 3600.0])
    with torch.no_grad():
        a = enc_all(ts, anchor_t, mask)
        b = enc_val(ts, anchor_t, mask)
    pad = {
        "valid_token_l2_all_tokens_mode": float(a[0, 4].norm()),
        "valid_token_l2_valid_tokens_mode": float(b[0, 4].norm()),
        "rel_feature0_all": float(a[0, 4, 0]) if False else None,
    }
    # relative-time channel is inside the MLP; compare pre-MLP by reimplementing scale
    rel = ts.to(torch.float64) - anchor_t.unsqueeze(1)
    scale_all = rel.abs().amax(dim=1, keepdim=True).clamp(min=1.0)
    rel_masked = rel.masked_fill(mask, 0.0)
    scale_valid = rel_masked.abs().amax(dim=1, keepdim=True).clamp(min=1.0)
    pad["scale_all_tokens"] = float(scale_all)
    pad["scale_valid_tokens"] = float(scale_valid)
    pad["rel_norm_real_token_all"] = float((rel / scale_all)[0, 4])
    pad["rel_norm_real_token_valid"] = float((rel / scale_valid)[0, 4])

    report = {"bins_vs_context_last": rows, "overall": overall, "per_device": per, "padding_scale": pad}
    path = OUT / "diagnosis.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({"overall": overall, "padding_scale": pad, "ls008": [x for x in per if x["device"].endswith("LS008")]}, indent=2))


if __name__ == "__main__":
    main()
