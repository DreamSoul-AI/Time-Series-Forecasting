"""论文图 2：平面图点灯序列 + 未见设备上的预测追踪（导师 9/8：要具体案例，展示人在屋内移动）。

两步：
  1) 找片段：扫描事件 CSV，找 window 分钟内「多个房间的灯先后亮起」的时段
     （某设备读数相对其前 6 小时中位数跳升 ≥ jump-sigma 个自身标准差算一次「亮起」）。
     按涉及的不同区域数、设备数排序，输出候选列表。
  2) 画图：上排 K 帧平面图快照，每盏灯按该时刻最近一次读数着色（设备内 min-max 归一化到 0–1），
     held-out 设备用红圈标出；下排每台 held-out 设备的真实曲线，叠加模型预测（可选 npz）。

预测 npz（可选）由 g2a_cache_features.py 产出，需含 query_time / device_name / pred / target
（归一化空间）。传 --stats-csv 时用该 CSV 的逐设备 mean/std 反归一化到 lux。

用法：
  # 只列候选片段
  python src/case_study_lightpath.py --house hh101 --csv .../hh101_..._test.csv --list --top 10
  # 画指定片段（不带预测）
  python src/case_study_lightpath.py --house hh101 --csv ... --start "2013-06-20 07:10" --minutes 30 \
      --heldout LS003 LS004 LS009 LS012 --out Two-tower/figures/case_hh101_xxx.png
  # 叠加预测
  ... --preds output/.../g2a_heldout_test.npz --stats-csv .../hh101_..._train.csv
"""

import argparse
from pathlib import Path

import matplotlib
import matplotlib.dates
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load_events(csv, house):
    df = pd.read_csv(csv)
    df["ts"] = pd.to_datetime(df["ts"], format="mixed")
    df["d_name"] = df["d_name"].astype(str).str.replace(f"{house}:", "", regex=False)
    return df.sort_values("ts").reset_index(drop=True)


def load_meta(house):
    sem = yaml.safe_load((ROOT / f"metadata/device_semantics/{house}.yml").read_text(encoding="utf-8"))
    area_of = {d: a["name"] for a in sem["house"]["areas"] for d in a["devices"]}
    coords = yaml.safe_load((ROOT / f"metadata/floorplans/{house}_coords.yml").read_text(encoding="utf-8"))
    return area_of, coords


def find_episodes(df, area_of, window_min=20, jump_sigma=1.0, top=10, night_only=True):
    """返回 [(start, n_areas, n_devices, 顺序描述)]。"""
    df = df.copy()
    stats = df.groupby("d_name")["d_value"].agg(["std"])
    # 相对前 6 小时中位数的跳升
    df["jump"] = False
    for name, g in df.groupby("d_name"):
        s = g.set_index("ts")["d_value"]
        med = s.rolling("6h", min_periods=5).median().shift(1)
        sd = max(float(stats.loc[name, "std"]), 1e-6)
        df.loc[g.index, "jump"] = ((s - med) / sd >= jump_sigma).to_numpy()
    jumps = df[df["jump"]].reset_index(drop=True)
    if night_only:
        # 白天全屋随日光一起变亮，不是人走动；只保留 18:00–06:00 的跳升（开灯）。
        h = jumps["ts"].dt.hour
        jumps = jumps[(h >= 18) | (h < 6)].reset_index(drop=True)
    episodes = []
    win = pd.Timedelta(minutes=window_min)
    i = 0
    while i < len(jumps):
        t0 = jumps.loc[i, "ts"]
        seg = jumps[(jumps["ts"] >= t0) & (jumps["ts"] < t0 + win)]
        order = seg.drop_duplicates("d_name")
        areas = order["d_name"].map(area_of).dropna().drop_duplicates().tolist()
        if len(order) >= 4 and len(areas) >= 3:
            desc = " -> ".join(f"{d}({area_of.get(d, '?')})" for d in order["d_name"])
            episodes.append((t0, len(areas), len(order), desc))
            i += len(seg)
        else:
            i += 1
    episodes.sort(key=lambda e: (-e[1], -e[2]))
    return episodes[:top]


def denorm_fn(stats_csv, house):
    if not stats_csv:
        return None
    s = pd.read_csv(stats_csv, usecols=["d_name", "d_value"])
    s["d_name"] = s["d_name"].astype(str).str.replace(f"{house}:", "", regex=False)
    st = s.groupby("d_name")["d_value"].agg(["mean", "std"])
    return lambda name, z: z * float(st.loc[name, "std"]) + float(st.loc[name, "mean"])


def render(df, area_of, coords, start, minutes, heldout, out, preds=None, stats_csv=None, house="", frames=6):
    t0 = pd.Timestamp(start)
    t1 = t0 + pd.Timedelta(minutes=minutes)
    # 需要窗口前一点历史来给出「当前读数」
    hist = df[(df["ts"] >= t0 - pd.Timedelta(hours=2)) & (df["ts"] <= t1)]
    devs = list(coords["devices"].keys())
    img = plt.imread(coords["image"])
    vmin = {d: hist[hist.d_name == d]["d_value"].min() for d in devs}
    vmax = {d: hist[hist.d_name == d]["d_value"].max() for d in devs}
    snaps = pd.date_range(t0, t1, periods=frames)

    n_h = len(heldout)
    fig = plt.figure(figsize=(4.4 * frames, 4.4 * img.shape[0] / img.shape[1] * 1.15 + 1.3 * max(n_h, 1) + 0.8))
    gs = fig.add_gridspec(2, frames, height_ratios=[4.4 * img.shape[0] / img.shape[1] * 1.15, 1.3 * max(n_h, 1)])
    cmap = plt.get_cmap("YlOrRd")
    for k, t in enumerate(snaps):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(t.strftime("%H:%M:%S"), fontsize=10)
        for d in devs:
            x, y = coords["devices"][d]
            g = hist[(hist.d_name == d) & (hist.ts <= t)]
            if g.empty or not np.isfinite(vmin[d]) or vmax[d] <= vmin[d]:
                level, has = 0.0, False
            else:
                level, has = float((g["d_value"].iloc[-1] - vmin[d]) / (vmax[d] - vmin[d])), True
            ax.scatter([x], [y], s=140, c=[cmap(level)] if has else ["lightgray"], edgecolors="k", linewidths=0.6, zorder=3)
            if d in heldout:
                ax.scatter([x], [y], s=320, facecolors="none", edgecolors="red", linewidths=1.8, zorder=4)
            if k == 0:
                ax.annotate(d, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=6)

    denorm = denorm_fn(stats_csv, house)
    pred_df = None
    if preds:
        a = np.load(preds, allow_pickle=False)
        pred_df = pd.DataFrame({
            "ts": pd.to_datetime(a["query_time"], unit="s"),
            "d_name": [str(n).replace(f"{house}:", "") for n in a["device_name"]],
            "pred": a["pred"], "target": a["target"],
        })
        pred_df = pred_df[(pred_df.ts >= t0) & (pred_df.ts <= t1)]
    gs_b = gs[1, :].subgridspec(max(n_h, 1), 1, hspace=0.5)
    for i, d in enumerate(heldout or devs[:1]):
        ax = fig.add_subplot(gs_b[i, 0])
        g = df[(df.d_name == d) & (df.ts >= t0) & (df.ts <= t1)]
        ax.plot(g["ts"], g["d_value"], "k.-", lw=1, ms=4, label="truth (lux)")
        if pred_df is not None:
            p = pred_df[pred_df.d_name == d]
            if len(p):
                y = p["pred"].to_numpy()
                if denorm is not None:
                    y = denorm(d, y)
                ax.plot(p["ts"], y, "r.", ms=4, alpha=0.7, label="model" + ("" if denorm else " (z)"))
        ax.set_ylabel(f"{d}\n{area_of.get(d, '')}", fontsize=8)
        ax.set_xlim(t0, t1)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7, loc="upper right")
        for t in snaps:
            ax.axvline(t, color="gray", lw=0.4, alpha=0.6)
    fig.suptitle(f"{house}  {t0:%Y-%m-%d %H:%M} – {t1:%H:%M}   red ring = held-out device", fontsize=11)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--house", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--window-min", type=int, default=20)
    ap.add_argument("--jump-sigma", type=float, default=1.0)
    ap.add_argument("--all-hours", action="store_true", help="默认只在 18:00–06:00 找片段（排除日光）")
    ap.add_argument("--start")
    ap.add_argument("--minutes", type=int, default=30)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--heldout", nargs="*", default=[])
    ap.add_argument("--preds")
    ap.add_argument("--stats-csv")
    ap.add_argument("--out")
    args = ap.parse_args()

    df = load_events(args.csv, args.house)
    area_of, coords = load_meta(args.house)
    if args.list or not args.start:
        for t0, na, nd, desc in find_episodes(df, area_of, args.window_min, args.jump_sigma, args.top,
                                             night_only=not args.all_hours):
            print(f"{t0}  areas={na} devices={nd}  {desc}")
        if not args.start:
            return
    render(df, area_of, coords, args.start, args.minutes, args.heldout, args.out or f"case_{args.house}.png",
           preds=args.preds, stats_csv=args.stats_csv, house=args.house, frames=args.frames)


if __name__ == "__main__":
    main()
