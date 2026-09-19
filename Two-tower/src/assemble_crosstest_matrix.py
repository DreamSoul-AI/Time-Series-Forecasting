"""组装 Hyper 交叉测试矩阵。

行 = 训练模型，列 = 测试口径(C1 单→单 / C2 多→单 / C3 多→多)。
数据来源：
  - Single-Tower 单→单/多→单、Dual E2 多→单：各自 training_summary.json 的
    test_prediction_metrics（原生口径，无需重跑）。
  - Hyper E3a C1/C2/C3：crosstest/*.json（eval-only 新前向）。

输出：
  - crosstest_matrix.csv（行=模型×设备，列=口径 RMSE）
  - 控制台：均值矩阵 + 一致性差值表（验证 hyper 降级≈基线）
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJ = Path("/root/Smart-Home-Assistant-pushu/Two-tower")
ST = PROJ / "output/exp_eq_singletower_17ls_perdev32_20260623"
MX = PROJ / "output/exp_eq_baseline_matrix_17ls_perdev32_20260618"
CT = ST / "crosstest"

DEV = ["LS003", "LS004", "LS005", "LS006", "LS007", "LS008", "LS010", "LS011",
       "LS012", "LS013", "LS014", "LS015", "LS016", "LS017", "LS018", "LS019", "LS020"]


def native_single_rmse(run_dir: Path) -> float:
    """单设备 run 的原生 test RMSE：总体 rmse 即该设备 RMSE。"""
    s = json.load(open(run_dir / "training_summary.json"))
    return s.get("test_prediction_metrics", {}).get("rmse")


def ct_rmse(path: Path) -> dict:
    j = json.load(open(path))
    return {k: v["rmse"] for k, v in j.get("per_device", {}).items()}


def ct_points(path: Path) -> dict:
    j = json.load(open(path))
    return {k: v["num_points"] for k, v in j.get("per_device", {}).items()}


def build():
    # --- 基线原生 ---
    st_single = {}  # ST 单→单 C1
    st_multi = {}   # ST 多→单 C2
    e2_multi = {}   # E2 多→单 C2
    for d in DEV:
        st_single[d] = native_single_rmse(ST / f"ST_singlectx_{d}_seed2")
        st_multi[d] = native_single_rmse(ST / f"ST_multictx_{d}_seed2")
        e2_multi[d] = native_single_rmse(MX / f"EQ_E2_multictx_{d}_seed2")

    # --- E3a 交叉 ---
    e3a_c1 = {}  # 单→单
    e3a_c2 = {}  # 多→单
    for d in DEV:
        e3a_c1[d] = ct_rmse(CT / f"E3a_C1_single_{d}.json").get(d)
        e3a_c2[d] = ct_rmse(CT / f"E3a_C2_multi_{d}.json").get(d)
    e3a_c3 = ct_rmse(CT / "E3a_C3_multi2multi.json")  # 多→多 per-device

    return st_single, st_multi, e2_multi, e3a_c1, e3a_c2, e3a_c3


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def mean_no_ls020(d):
    return mean([v for k, v in d.items() if k != "LS020"])


def fmt(x):
    return f"{x:.3f}" if x is not None else "  -  "


def main():
    st_single, st_multi, e2_multi, e3a_c1, e3a_c2, e3a_c3 = build()

    # ---------- CSV ----------
    out_csv = ST / "crosstest_matrix.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device",
                    "ST_C1_single", "E3a_C1_single",
                    "ST_C2_multi", "E2_C2_multi", "E3a_C2_multi",
                    "E3a_C3_multi2multi"])
        for d in DEV:
            w.writerow([d,
                        st_single[d], e3a_c1[d],
                        st_multi[d], e2_multi[d], e3a_c2[d],
                        e3a_c3.get(d)])

    # ---------- 均值矩阵 ----------
    print("=" * 78)
    print("交叉测试矩阵：均值 test RMSE（行=模型，列=测试口径）")
    print("=" * 78)
    print(f"{'模型':<18} {'C1 单→单':>12} {'C2 多→单':>12} {'C3 多→多':>12}")
    print("-" * 78)
    print(f"{'Single-Tower':<18} {fmt(mean(st_single.values())):>12} {fmt(mean(st_multi.values())):>12} {'N/A(做不了)':>12}")
    print(f"{'Dual E2':<18} {'-':>12} {fmt(mean(e2_multi.values())):>12} {'N/A(做不了)':>12}")
    print(f"{'Hyper E3a':<18} {fmt(mean(e3a_c1.values())):>12} {fmt(mean(e3a_c2.values())):>12} {fmt(mean(e3a_c3.values())):>12}")
    print()
    print("（剔除离群 LS020 后的均值）")
    print(f"{'Single-Tower':<18} {fmt(mean_no_ls020(st_single)):>12} {fmt(mean_no_ls020(st_multi)):>12} {'N/A':>12}")
    print(f"{'Dual E2':<18} {'-':>12} {fmt(mean_no_ls020(e2_multi)):>12} {'N/A':>12}")
    print(f"{'Hyper E3a':<18} {fmt(mean_no_ls020(e3a_c1)):>12} {fmt(mean_no_ls020(e3a_c2)):>12} {fmt(mean_no_ls020(e3a_c3)):>12}")

    # ---------- 一致性差值表 C1 ----------
    print("\n" + "=" * 78)
    print("一致性校验 C1 单→单：Hyper E3a 降级 vs Single-Tower 原生")
    print("=" * 78)
    print(f"{'设备':<8} {'E3a@C1':>10} {'ST单→单':>10} {'差(E3a-ST)':>12}")
    diffs = []
    for d in DEV:
        diff = e3a_c1[d] - st_single[d]
        diffs.append(diff)
        print(f"{d:<8} {e3a_c1[d]:10.3f} {st_single[d]:10.3f} {diff:+12.3f}")
    print(f"{'均值差':<8} {'':<21} {mean(diffs):+12.3f}")

    # ---------- 一致性差值表 C2 ----------
    print("\n" + "=" * 78)
    print("一致性校验 C2 多→单：Hyper E3a 降级 vs Single-Tower / E2 原生")
    print("=" * 78)
    print(f"{'设备':<8} {'E3a@C2':>10} {'ST多→单':>10} {'E2':>10} {'差(E3a-ST)':>12} {'差(E3a-E2)':>12}")
    d_st = []
    d_e2 = []
    for d in DEV:
        ds = e3a_c2[d] - st_multi[d]
        de = e3a_c2[d] - e2_multi[d]
        d_st.append(ds)
        d_e2.append(de)
        print(f"{d:<8} {e3a_c2[d]:10.3f} {st_multi[d]:10.3f} {e2_multi[d]:10.3f} {ds:+12.3f} {de:+12.3f}")
    print(f"{'均值差':<8} {'':<32} {mean(d_st):+12.3f} {mean(d_e2):+12.3f}")

    print(f"\n矩阵已写出: {out_csv}")


if __name__ == "__main__":
    main()
