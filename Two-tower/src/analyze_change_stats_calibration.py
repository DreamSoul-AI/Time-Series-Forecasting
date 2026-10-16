"""导师 9/1 两问的离线分析（复用 change-only npz，无需任何前向/重训）。

问 1「统计一下数据量，不同的类型」：
  按 delta = |target - last_value|（σ 单位）分档，给出 val/test 每档点数、占比、
  每档模型与 last-value 的 nRMSE、以及总平方误差的质量分解（MSE 被哪一档主导）。
  另给每设备的不变点占比与 σ 的物理单位（lux）。

问 2「MSE 被不变点带偏，怎么校准 / 加分类器」：
  两种免训练的后处理校准，参数只在 val 上定，test 上验证：
    shrink  pred' = last + α (pred - last)，α 闭式最小二乘
    gate    |pred - last| ≤ τσ 时直接输出 last（相当于「预测变化太小就判不变」，
            是分类器方案的零参数近似）
    gate+shrink 二者叠加（先 gate 再对剩余点 shrink，α 在 gate 后重新拟合）
  没有 last_value 的 fallback 点（<1.2%）保持原预测。

用法：python src/analyze_change_stats_calibration.py
输出：output/exp_g1_heldout_20260826/change_only/stats_calibration.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/root/serverC_two_tower/output/exp_g1_heldout_20260826/change_only")
RUNS = {"g1_semantic": "G1 semantic", "g1_learned": "G1 learned", "e3a_seen": "E3a seen"}
HELD_OUT = ("LS003", "LS004", "LS009", "LS012")
BIN_EDGES = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, np.inf)
TRAIN_CSV = (
    "/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits/"
    "hh101_20120720_20130725_15LS_train.csv"
)

# vocab 顺序 = 全 15 设备名排序（data_module._build_sensor_vocab），held-out 4 台的 id：
# 由 change_only json 的 per_device 键与 macro json 对齐可反查；这里直接从 json 读映射。


def load_id_map():
    d = json.load(open(OUT / "g1_semantic.json"))
    names = list(d["val"]["subsets"]["all"]["model"]["per_device"].keys())
    # npz 里 device_id 是 vocab id；用每设备 n 对齐名字
    arr = np.load(OUT / "g1_semantic_val_points.npz")
    ids, counts = np.unique(arr["device_id"], return_counts=True)
    n_by_name = {k: v["n"] for k, v in d["val"]["subsets"]["all"]["model"]["per_device"].items()}
    id_map = {}
    for i, c in zip(ids, counts):
        matches = [nm for nm, n in n_by_name.items() if n == c]
        assert len(matches) == 1, (i, c, matches)
        id_map[int(i)] = matches[0]
    return id_map


def device_sigmas():
    df = pd.read_csv(TRAIN_CSV)
    val_key = "value" if "value" in df.columns else "d_value"
    out = {}
    for name, g in df[df["d_name"].isin(HELD_OUT)].groupby("d_name"):
        v = pd.to_numeric(g[val_key], errors="coerce").fillna(0.0).to_numpy(np.float32)
        out[name] = {"mean_lux": float(v.mean()), "std_lux": float(v.std()), "n_train_events": int(v.size)}
    return out


def bin_label(lo, hi):
    if hi == 0.1 and lo == 0.0:
        return "(0, 0.1]"
    return f"({lo}, {hi}]" if np.isfinite(hi) else f"> {lo}"


def bin_table(pred, y, lv, has, dev, id_map):
    delta = np.abs(y - lv)
    rows = []
    sq_model = (pred - y) ** 2
    sq_lv = (lv - y) ** 2
    tot_model = sq_model[has].sum()
    tot_lv = sq_lv[has].sum()
    n_has = int(has.sum())

    sels = [("delta = 0（完全不变）", has & (delta == 0))]
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        sels.append((bin_label(lo, hi), has & (delta > lo) & (delta <= hi)))
    for label, m in sels:
        rows.append({
            "bin": label,
            "n": int(m.sum()),
            "share": float(m.sum() / n_has),
            "model_nrmse": float(np.sqrt(sq_model[m].mean())) if m.any() else None,
            "lastvalue_nrmse": float(np.sqrt(sq_lv[m].mean())) if m.any() else None,
            "model_sqerr_mass": float(sq_model[m].sum() / tot_model),
            "lastvalue_sqerr_mass": float(sq_lv[m].sum() / tot_lv),
        })
    per_dev_unchanged = {}
    for i, nm in id_map.items():
        md = has & (dev == i)
        per_dev_unchanged[nm] = {
            "n": int(md.sum()),
            "unchanged_share": float((md & (delta == 0)).sum() / md.sum()),
            "le_0.25_share": float((md & (delta <= 0.25)).sum() / md.sum()),
        }
    return rows, per_dev_unchanged, {
        "identity_rms_on_unchanged": float(np.sqrt(((pred - lv)[has & (delta == 0)] ** 2).mean())),
        "n_has_last": n_has,
    }


def metrics(pred, y, dev):
    err = pred - y
    pooled = float(np.sqrt((err ** 2).mean()))
    per = [float(np.sqrt((err[dev == i] ** 2).mean())) for i in np.unique(dev)]
    return pooled, float(np.mean(per))


def bin_metrics(pred, y, lv0, has, sel_bins):
    """给定原始 last_value 定义的分档，算校准后每档 nRMSE。"""
    return {label: float(np.sqrt(((pred[m] - y[m]) ** 2).mean())) for label, m in sel_bins if m.any()}


def calibrate(run):
    data = {}
    for split in ("val", "test"):
        arr = np.load(OUT / f"{run}_{split}_points.npz")
        data[split] = {k: arr[k].astype(np.float64) if arr[k].dtype != bool else arr[k] for k in arr.files}

    v = data["val"]
    d_v = v["pred"] - v["last_value"]
    resid_v = v["target"] - v["last_value"]
    hv = v["has_last"]

    # shrink：闭式 α*
    alpha = float((d_v[hv] * resid_v[hv]).sum() / (d_v[hv] ** 2).sum())

    # gate：τ 网格，val pooled 最优
    taus = np.arange(0.025, 1.001, 0.025)
    best_tau, best_rmse = None, np.inf
    for tau in taus:
        p = v["pred"].copy()
        g = hv & (np.abs(d_v) <= tau)
        p[g] = v["last_value"][g]
        r = float(np.sqrt(((p - v["target"]) ** 2).mean()))
        if r < best_rmse:
            best_tau, best_rmse = float(tau), r

    # gate+shrink：gate 后对未被 gate 的点重新拟合 α
    g_v = hv & (np.abs(d_v) <= best_tau)
    keep = hv & ~g_v
    alpha2 = float((d_v[keep] * resid_v[keep]).sum() / (d_v[keep] ** 2).sum())

    out = {"alpha": alpha, "gate_tau": best_tau, "alpha_after_gate": alpha2, "splits": {}}
    for split in ("val", "test"):
        s = data[split]
        d = s["pred"] - s["last_value"]
        h = s["has_last"]
        variants = {"raw": s["pred"].copy(), "last_value": np.where(h, s["last_value"], s["pred"])}
        p = s["pred"].copy(); p[h] = s["last_value"][h] + alpha * d[h]
        variants["shrink"] = p
        p = s["pred"].copy(); g = h & (np.abs(d) <= best_tau); p[g] = s["last_value"][g]
        variants["gate"] = p
        p2 = p.copy(); k = h & ~g; p2[k] = s["last_value"][k] + alpha2 * d[k]
        variants["gate+shrink"] = p2

        delta = np.abs(s["target"] - s["last_value"])
        sel_bins = [("delta=0", h & (delta == 0))] + [
            (bin_label(lo, hi), h & (delta > lo) & (delta <= hi))
            for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:])
        ]
        res = {}
        for name, p in variants.items():
            pooled, macro = metrics(p, s["target"], s["device_id"])
            res[name] = {
                "pooled": pooled, "macro": macro,
                "per_bin_nrmse": bin_metrics(p, s["target"], s["last_value"], h, sel_bins),
            }
        out["splits"][split] = res
    return out, data


def main():
    id_map = load_id_map()
    sigmas = device_sigmas()
    result = {"device_sigmas_lux": sigmas, "id_map": id_map}

    print("== held-out 设备的 σ（lux，train 统计）")
    for k, s in sorted(sigmas.items()):
        print(f"  {k}: std={s['std_lux']:.2f} mean={s['mean_lux']:.2f} n_train={s['n_train_events']}")

    calib, sem_data = calibrate("g1_semantic")
    result["calibration_g1_semantic"] = calib

    for split in ("val", "test"):
        s = sem_data[split]
        rows, per_dev, extra = bin_table(
            s["pred"], s["target"], s["last_value"], s["has_last"], s["device_id"], id_map
        )
        result[f"bins_{split}"] = {"rows": rows, "per_device": per_dev, **extra}
        print(f"\n== {split.upper()} delta 分档（n_has_last={extra['n_has_last']}，semantic）")
        print(f"{'bin':<20}{'n':>9}{'share':>8}{'model':>8}{'last':>8}{'模型误差质量':>10}{'last误差质量':>10}")
        for r in rows:
            print(f"{r['bin']:<20}{r['n']:>9}{r['share']:>8.1%}{r['model_nrmse']:>8.3f}"
                  f"{r['lastvalue_nrmse']:>8.3f}{r['model_sqerr_mass']:>12.1%}{r['lastvalue_sqerr_mass']:>12.1%}")
        print(f"  不变点上模型偏离恒等的 RMS：{extra['identity_rms_on_unchanged']:.4f}")
        print("  每设备不变占比：", {k: f"{v['unchanged_share']:.1%}" for k, v in per_dev.items()})

    print(f"\n== 校准（semantic；α={calib['alpha']:.3f}, τ={calib['gate_tau']:.3f}σ, "
          f"gate后α={calib['alpha_after_gate']:.3f}；参数全部只在 val 上定）")
    for split in ("val", "test"):
        print(f"  -- {split}")
        for name, m in calib["splits"][split].items():
            big = m["per_bin_nrmse"].get("> 1.0") or m["per_bin_nrmse"].get("(1.0, 2.0]")
            print(f"    {name:<12} pooled={m['pooled']:.4f} macro={m['macro']:.4f} "
                  f"（(1,2]σ 档 {m['per_bin_nrmse'].get('(1.0, 2.0]', float('nan')):.3f}）")

    # 其余两个 checkpoint 只给校准总表
    for run in ("g1_learned", "e3a_seen"):
        calib_r, _ = calibrate(run)
        result[f"calibration_{run}"] = calib_r
        print(f"\n== 校准（{RUNS[run]}；α={calib_r['alpha']:.3f}, τ={calib_r['gate_tau']:.3f}σ）")
        for split in ("val", "test"):
            m = calib_r["splits"][split]
            print(f"  {split}: raw pooled={m['raw']['pooled']:.4f} -> gate+shrink {m['gate+shrink']['pooled']:.4f}"
                  f" | macro {m['raw']['macro']:.4f} -> {m['gate+shrink']['macro']:.4f}")

    with open(OUT / "stats_calibration.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, default=float)
    print(f"\nSaved: {OUT / 'stats_calibration.json'}")


if __name__ == "__main__":
    main()
