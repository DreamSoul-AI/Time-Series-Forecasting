"""汇总论文表 1（held-out 房屋）：四条基线 + gap，按房屋一行，末行平均。

读取 output/exp_paper_multihouse_d{days}/{run}_seed2/macro_nrmse.json：
  single_{H}         列(1) 单独训上限
  joint_all6         列(2) 联合含 H —— 从 per-device 结果按 "H:" 前缀取子集重算
  loo_{H}_semantic   列(3) 零样本（语义）—— 主角
  loo_{H}_learned    列(4) 零样本（ID，下界）
  gap = (3) − (1)
缺失的 run 显示为 "-"，脚本可在任意时刻重复运行。

用法：python src/assemble_paper_table1.py --days 30 [--split test] [--metric macro]
输出：docs 表格打印到 stdout，并写 output/exp_paper_multihouse_d{days}/table1_{split}.md / .json
"""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOUSES = ["hh101", "hh102", "hh103", "hh104", "hh105", "hh106"]


def load(days, run):
    p = ROOT / f"output/exp_paper_multihouse_d{days}/{run}_seed2/macro_nrmse.json"
    return json.load(open(p)) if p.exists() else None


def subset_metrics(split_res, prefix):
    """从 per-device 结果里取某房屋子集，重算 pooled 与 macro。"""
    rm = split_res["per_device_normalized_rmse"]
    ns = split_res.get("per_device_num_points", {})
    devs = [d for d in rm if d.startswith(prefix)]
    if not devs:
        return None
    macro = sum(rm[d] for d in devs) / len(devs)
    if all(d in ns for d in devs) and sum(ns[d] for d in devs) > 0:
        pooled = math.sqrt(sum(ns[d] * rm[d] ** 2 for d in devs) / sum(ns[d] for d in devs))
    else:
        pooled = float("nan")
    return {"pooled": pooled, "macro": macro}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--metric", default="macro", choices=["macro", "pooled"])
    args = ap.parse_args()
    d, split, m = args.days, args.split, args.metric

    joint = load(d, "joint_all6")
    rows, table = [], {}
    for h in HOUSES:
        cells = {}
        r = load(d, f"single_{h}")
        cells["single"] = r[split][f"{m}_normalized_rmse"] if r else None
        cells["joint_incl"] = subset_metrics(joint[split], f"{h}:")[m] if joint else None
        r = load(d, f"loo_{h}_semantic")
        cells["zero_shot_semantic"] = r[split][f"{m}_normalized_rmse"] if r else None
        r = load(d, f"loo_{h}_learned")
        cells["zero_shot_learned"] = r[split][f"{m}_normalized_rmse"] if r else None
        cells["gap"] = (cells["zero_shot_semantic"] - cells["single"]) if (cells["single"] is not None and cells["zero_shot_semantic"] is not None) else None
        table[h] = cells
        rows.append((h, cells))

    keys = ["single", "joint_incl", "zero_shot_semantic", "zero_shot_learned", "gap"]
    avg = {k: (sum(c[k] for _, c in rows if c[k] is not None) / max(1, sum(c[k] is not None for _, c in rows))
               if any(c[k] is not None for _, c in rows) else None) for k in keys}
    table["mean"] = avg

    fmt = lambda v: "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"
    lines = [f"表 1 held-out 房屋（{split} {m} nRMSE，{d} 天切片）", "",
             "| held-out 房屋 | 单独训（上限） | 联合含 H | 零样本·语义 | 零样本·ID（下界） | gap = 零样本−上限 |",
             "|---|---|---|---|---|---|"]
    for h, c in rows + [("平均", avg)]:
        lines.append(f"| {h} | " + " | ".join(fmt(c[k]) for k in keys) + " |")
    text = "\n".join(lines)
    print(text)
    out_dir = ROOT / f"output/exp_paper_multihouse_d{d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"table1_{split}_{m}.md").write_text(text + "\n", encoding="utf-8")
    json.dump(table, open(out_dir / f"table1_{split}_{m}.json", "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
