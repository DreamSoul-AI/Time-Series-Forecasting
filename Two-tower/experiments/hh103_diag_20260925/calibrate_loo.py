#!/usr/bin/env python3
"""Constant and conditional calibration on the frozen strict LOO checkpoint.

Fit only on the earlier 70% of source-val query times. The later 30% is the
selection block. hh103 June test is scored once after the weights are frozen;
it is not used to choose alpha or features.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/root/autodl-tmp/hh103_diag_20260925")
LOO = Path("/root/serverC_two_tower/output/exp_strict_hh103_tail_ctx_20260924/loo_hh103_semantic")
DATA = Path("/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits_d30_tail")
WINDOW = 21600.0


def calendar_seconds(ts: pd.Series) -> np.ndarray:
    t = pd.to_datetime(ts, format="mixed")
    base = t.min()
    week = base.normalize() - pd.Timedelta(days=int(base.weekday()))
    return (t - week).dt.total_seconds().to_numpy(np.float64)


def context_last(frame: pd.DataFrame, events: pd.DataFrame, means: dict) -> np.ndarray:
    events = events.copy()
    events["_t"] = calendar_seconds(events.ts)
    streams = {
        n: (np.sort(g._t.to_numpy(np.float64)), g.d_value.to_numpy(np.float64)[np.argsort(g._t.to_numpy())])
        for n, g in events.groupby("d_name", sort=False)
    }
    # recompute values in time order properly
    streams = {}
    for n, g in events.groupby("d_name", sort=False):
        order = np.argsort(g._t.to_numpy(np.float64), kind="mergesort")
        streams[n] = (g._t.to_numpy(np.float64)[order], g.d_value.to_numpy(np.float64)[order])
    q = frame.query_time.to_numpy(np.float64)
    anchor = q - frame.horizon_sec.to_numpy(np.float64)
    names = frame.device_name.astype(str).to_numpy()
    last = np.empty(len(frame))
    missing = np.zeros(len(frame), dtype=bool)
    for name, idx in frame.groupby("device_name").groups.items():
        idx = np.asarray(idx)
        times, values = streams[name]
        k = np.searchsorted(times, anchor[idx], side="left") - 1
        ok = (k >= 0) & ((anchor[idx] - times[np.clip(k, 0, None)]) > 0) & ((anchor[idx] - times[np.clip(k, 0, None)]) <= WINDOW)
        last[idx[ok]] = values[k[ok]]
        missing[idx[~ok]] = True
        last[idx[~ok]] = means[name]
    return last, missing


def score(pred, y, std):
    z = (pred - y) / std
    return float(np.sqrt(np.mean(z ** 2)))


def macro(pred, y, std, names):
    vals = []
    for name in sorted(set(names)):
        m = names == name
        if std[m][0] > 0:
            vals.append(score(pred[m], y[m], std[m]))
    return float(np.mean(vals))


def design(d, horizon, qtime):
    hour = np.remainder(qtime, 86400.0) / 86400.0 * 2 * np.pi
    return np.column_stack([
        np.ones(len(d)),
        np.abs(d),
        np.log1p(np.clip(horizon, 0, None) / 1800.0),
        np.sin(hour),
        np.cos(hour),
    ])


def fit_const(d, r):
    return float((d * r).sum() / (d * d).sum())


def fit_cond(x, d, r):
    # r ≈ (w·x) * d  =>  r ≈ w·(x * d)
    a = x * d[:, None]
    w, *_ = np.linalg.lstsq(a, r, rcond=None)
    return w


def main():
    train = pd.read_csv(DATA / "multi_loo_hh103_d30_train.csv")
    stats = train.groupby("d_name").d_value.agg(mean="mean", std=lambda s: float(np.std(s.to_numpy())))
    means = stats["mean"].to_dict()
    stds = stats["std"].to_dict()
    val_events = pd.read_csv(DATA / "multi_loo_hh103_d30_val.csv")
    val = pd.read_csv(LOO / "best_model_val_predictions.csv")
    # source houses only; drop devices with no source-train std
    ok = val.device_name.isin(stds) & val.device_name.map(lambda n: stds.get(n, 0) > 0)
    dropped = int((~ok).sum())
    val = val.loc[ok].reset_index(drop=True)
    last, missing = context_last(val, val_events, means)
    y = val.label.to_numpy(np.float64)
    p = val.prediction.to_numpy(np.float64)
    names = val.device_name.astype(str).to_numpy()
    std = np.array([stds[n] for n in names])
    q = val.query_time.to_numpy(np.float64)
    horizon = val.horizon_sec.to_numpy(np.float64)
    d = (p - last) / std
    r = (y - last) / std
    cutoff = float(np.quantile(q, 0.70))
    fit = q < cutoff
    sel = ~fit
    a = fit_const(d[fit], r[fit])
    w = fit_cond(design(d[fit], horizon[fit], q[fit]), d[fit], r[fit])

    def apply_cond(mask_d, mask_h, mask_q):
        x = design(mask_d, mask_h, mask_q)
        return (x @ w) * mask_d

    blocks = {}
    for tag, m in (("fit", fit), ("select", sel)):
        raw = last[m] + d[m] * std[m]
        const_p = last[m] + a * d[m] * std[m]
        cond_z = apply_cond(d[m], horizon[m], q[m])
        cond_p = last[m] + cond_z * std[m]
        blocks[tag] = {
            "n": int(m.sum()),
            "raw_pooled": score(raw, y[m], std[m]),
            "const_pooled": score(const_p, y[m], std[m]),
            "cond_pooled": score(cond_p, y[m], std[m]),
            "const_macro": macro(const_p, y[m], std[m], names[m]),
            "cond_macro": macro(cond_p, y[m], std[m], names[m]),
            "raw_macro": macro(raw, y[m], std[m], names[m]),
        }
    # freeze weights, score June test once
    test = pd.read_csv(LOO / "best_model_test_predictions.csv")
    t_events = pd.read_csv(DATA / "single_hh103_d30_test.csv")
    t_train = pd.read_csv(DATA / "single_hh103_d30_train.csv")
    tstats = t_train.groupby("d_name").d_value.agg(mean="mean", std=lambda s: float(np.std(s.to_numpy())))
    t_last, t_miss = context_last(test, t_events, tstats["mean"].to_dict())
    ty = test.label.to_numpy(np.float64)
    tp = test.prediction.to_numpy(np.float64)
    tnames = test.device_name.astype(str).to_numpy()
    tstd = np.array([float(tstats.loc[n, "std"]) for n in tnames])
    tq = test.query_time.to_numpy(np.float64)
    th = test.horizon_sec.to_numpy(np.float64)
    td = (tp - t_last) / tstd
    tr = (ty - t_last) / tstd
    tconst = t_last + a * td * tstd
    tcond = t_last + apply_cond(td, th, tq) * tstd
    test_scores = {
        "n": int(len(test)),
        "raw_pooled": score(tp, ty, tstd),
        "const_pooled": score(tconst, ty, tstd),
        "cond_pooled": score(tcond, ty, tstd),
        "raw_macro": macro(tp, ty, tstd, tnames),
        "const_macro": macro(tconst, ty, tstd, tnames),
        "cond_macro": macro(tcond, ty, tstd, tnames),
        "history_missing": float(t_miss.mean()),
        "alpha_const": a,
        "cond_weights": w.tolist(),
        "source_val_rows_used": int(len(val)),
        "source_val_rows_dropped_no_train_std": dropped,
        "time_cutoff_query_sec": cutoff,
        "note": "alpha and conditional weights fit on source-val query_time < 70th percentile only",
    }
    report = {"source_blocks": blocks, "hh103_test_frozen": test_scores}
    (OUT / "calibration.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
