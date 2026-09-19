"""组装交叉测试矩阵（加正则重训 Hyper 版）。

行 = 训练模型，列 = 测试口径(C1 单→单 / C2 多→单 / C3 多→多)。
数据来源：
  - Single-Tower 单→单/多→单、Dual E2 多→单：各自 training_summary.json 原生结果。
  - Hyper E3a(reg) C1/C2：exp_eq_e3a_hyper_reg.../crosstest/*.json（新 checkpoint）。
  - Hyper E3a(reg) C3：C3_multi2multi_final.json。
  - 附带对照：过拟合版 Hyper（旧 crosstest）。

输出：crosstest_matrix_reg.csv + 控制台矩阵 + 一致性差值表 + 新旧 hyper 对照。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJ = Path("/root/Smart-Home-Assistant-pushu/Two-tower")
ST = PROJ / "output/exp_eq_singletower_17ls_perdev32_20260623"
MX = PROJ / "output/exp_eq_baseline_matrix_17ls_perdev32_20260618"
REG = PROJ / "output/exp_eq_e3a_hyper_reg_perdev32_20260624"
REG_CT = REG / "crosstest"
OLD_CT = ST / "crosstest"  # 过拟合版 hyper 的旧交叉测试

DEV = ["LS003", "LS004", "LS005", "LS006", "LS007", "LS008", "LS010", "LS011",
       "LS012", "LS013", "LS014", "LS015", "LS016", "LS017", "LS018", "LS019", "LS020"]


def native_single_rmse(run_dir: Path) -> float:
    s = json.load(open(run_dir / "training_summary.json"))
    return s.get("test_prediction_metrics", {}).get("rmse")


def ct_rmse(path: Path) -> dict:
    j = json.load(open(path))
    return {k: v["rmse"] for k, v in j.get("per_device", {}).items()}


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def mean_no20(d):
    return mean([v for k, v in d.items() if k != "LS020"])


def fmt(x):
    return f"{x:.3f}" if x is not None else "  -  "


def build():
    st_single, st_multi, e2_multi = {}, {}, {}
    reg_c1, reg_c2 = {}, {}
    old_c1, old_c2 = {}, {}
    for d in DEV:
        st_single[d] = native_single_rmse(ST / f"ST_singlectx_{d}_seed2")
        st_multi[d] = native_single_rmse(ST / f"ST_multictx_{d}_seed2")
        e2_multi[d] = native_single_rmse(MX / f"EQ_E2_multictx_{d}_seed2")
        reg_c1[d] = ct_rmse(REG_CT / f"E3a_reg_C1_single_{d}.json").get(d)
        reg_c2[d] = ct_rmse(REG_CT / f"E3a_reg_C2_multi_{d}.json").get(d)
        old_c1[d] = ct_rmse(OLD_CT / f"E3a_C1_single_{d}.json").get(d)
        old_c2[d] = ct_rmse(OLD_CT / f"E3a_C2_multi_{d}.json").get(d)
    reg_c3 = ct_rmse(REG / "C3_multi2multi_final.json")
    old_c3 = ct_rmse(OLD_CT / "E3a_C3_multi2multi.json")
    return (st_single, st_multi, e2_multi, reg_c1, reg_c2, reg_c3,
            old_c1, old_c2, old_c3)


def main():
    (st_single, st_multi, e2_multi, reg_c1, reg_c2, reg_c3,
     old_c1, old_c2, old_c3) = build()

    out_csv = REG / "crosstest_matrix_reg.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device",
                    "ST_C1_single", "HyperReg_C1_single",
                    "ST_C2_multi", "E2_C2_multi", "HyperReg_C2_multi",
                    "HyperReg_C3_multi2multi"])
        for d in DEV:
            w.writerow([d, st_single[d], reg_c1[d],
                        st_multi[d], e2_multi[d], reg_c2[d], reg_c3.get(d)])

    print("=" * 80)
    print("交叉测试矩阵（加正则 Hyper）：均值 test RMSE，行=模型，列=测试口径")
    print("=" * 80)
    print(f"{'模型':<20} {'C1 单→单':>12} {'C2 多→单':>12} {'C3 多→多':>12}")
    print("-" * 80)
    print(f"{'Single-Tower':<20} {fmt(mean(st_single.values())):>12} {fmt(mean(st_multi.values())):>12} {'N/A':>12}")
    print(f"{'Dual E2':<20} {'-':>12} {fmt(mean(e2_multi.values())):>12} {'N/A':>12}")
    print(f"{'Hyper(reg)':<20} {fmt(mean(reg_c1.values())):>12} {fmt(mean(reg_c2.values())):>12} {fmt(mean(reg_c3.values())):>12}")
    print()
    print("（剔除离群 LS020）")
    print(f"{'Single-Tower':<20} {fmt(mean_no20(st_single)):>12} {fmt(mean_no20(st_multi)):>12} {'N/A':>12}")
    print(f"{'Dual E2':<20} {'-':>12} {fmt(mean_no20(e2_multi)):>12} {'N/A':>12}")
    print(f"{'Hyper(reg)':<20} {fmt(mean_no20(reg_c1)):>12} {fmt(mean_no20(reg_c2)):>12} {fmt(mean_no20(reg_c3)):>12}")

    # 新旧 hyper 对照
    print("\n" + "=" * 80)
    print("Hyper 新旧对照（剔除 LS020 均值）：加正则 vs 过拟合版")
    print("=" * 80)
    print(f"{'口径':<12} {'过拟合版':>12} {'加正则':>12} {'改善':>12}")
    for label, old, new in [("C1 单→单", old_c1, reg_c1),
                             ("C2 多→单", old_c2, reg_c2),
                             ("C3 多→多", old_c3, reg_c3)]:
        o, n = mean_no20(old), mean_no20(new)
        print(f"{label:<12} {o:12.3f} {n:12.3f} {n - o:+12.3f}")

    # 一致性 C1
    print("\n" + "=" * 80)
    print("一致性 C1 单→单：Hyper(reg) 降级 vs Single-Tower 原生")
    print("=" * 80)
    print(f"{'设备':<8} {'Hyper(reg)':>11} {'ST单→单':>10} {'差':>10}")
    diffs = []
    for d in DEV:
        diff = reg_c1[d] - st_single[d]
        diffs.append(diff)
        print(f"{d:<8} {reg_c1[d]:11.3f} {st_single[d]:10.3f} {diff:+10.3f}")
    print(f"{'均值差(全)':<8} {'':<21} {mean(diffs):+10.3f}")
    print(f"{'均值差(无20)':<8} {'':<21} {mean(diffs[:-1]):+10.3f}")

    # 一致性 C2
    print("\n" + "=" * 80)
    print("一致性 C2 多→单：Hyper(reg) 降级 vs Single-Tower / E2 原生")
    print("=" * 80)
    print(f"{'设备':<8} {'Hyper(reg)':>11} {'ST多→单':>10} {'E2':>10} {'差(-ST)':>10} {'差(-E2)':>10}")
    d_st, d_e2 = [], []
    for d in DEV:
        ds = reg_c2[d] - st_multi[d]
        de = reg_c2[d] - e2_multi[d]
        d_st.append(ds)
        d_e2.append(de)
        print(f"{d:<8} {reg_c2[d]:11.3f} {st_multi[d]:10.3f} {e2_multi[d]:10.3f} {ds:+10.3f} {de:+10.3f}")
    print(f"{'均值差(全)':<8} {'':<32} {mean(d_st):+10.3f} {mean(d_e2):+10.3f}")
    print(f"{'均值差(无20)':<8} {'':<32} {mean(d_st[:-1]):+10.3f} {mean(d_e2[:-1]):+10.3f}")

    print(f"\n矩阵写出: {out_csv}")


if __name__ == "__main__":
    main()
