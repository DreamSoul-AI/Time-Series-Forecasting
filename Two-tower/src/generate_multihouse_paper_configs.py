"""生成论文表 1（held-out 房屋）所需的多房屋配置（EXPERIMENT_PLAN_PAPER_20260908 §3–§4）。

以 hh101_g1_semantic_heldout.yml（E3a + 语义 embedding）为模板，只改数据与设备列表：
  single_{H}         单房屋单独训（上限）                 train/val/test = single_{H}_d30
  joint_all6         联合训、含全部房屋                    train/val/test = multi_all6_d30
  loo_{H}_semantic   联合训、不含 H，H 上零样本（主角）    train = multi_loo_{H}_d30，val/test = single_{H}_d30
  loo_{H}_learned    同上但 ID embedding（下界）
词表与逐设备归一化统计统一来自 multi_all6_d30_train（dataset.vocab_stats_csv），
否则 held-out 房屋的设备不在训练词表里。context/query 设备 = 该配置涉及房屋的全部设备。

用法：python src/generate_multihouse_paper_configs.py [--days 30] [--epochs 20]
输出：configs/paper_multihouse_d{days}/*.yml 与 run_paper_multihouse_d{days}.sh
"""

import argparse
import copy
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
HOUSES = ["hh101", "hh102", "hh103", "hh104", "hh105", "hh106"]
TEMPLATE = ROOT / "configs/hh101_g1_semantic_heldout.yml"
DATA_ROOT = "/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision"


def devices_in(csv_path: Path) -> list[str]:
    return sorted(pd.read_csv(csv_path, usecols=["d_name"])["d_name"].astype(str).unique().tolist())


def make_config(base: dict, name: str, train_csv: str, val_csv: str, test_csv: str,
                vocab_csv: str, sensors: list[str], mode: str, days: int, epochs: int, note: str) -> dict:
    cfg = copy.deepcopy(base)
    cfg["dataset"].update({
        "data_dir": f"{DATA_ROOT}/splits_d{days}",
        "train_csv": train_csv, "val_csv": val_csv, "test_csv": test_csv,
        "vocab_stats_csv": vocab_csv,
    })
    cfg["control"]["subset"] = f"paper-multihouse-d{days}-{name}"
    cfg["control"]["run_lock"] = True
    cfg["checkpoint"]["dir"] = f"output/exp_paper_multihouse_d{days}/{name}_seed2"
    cfg["experiment_note"] = note
    cfg["model"]["device_embedding_mode"] = mode
    if mode == "semantic":
        cfg["model"]["semantic_device_embedding_path"] = "metadata/device_semantics/multi_hh101_106_minilm_l6_v2.npz"
    else:
        cfg["model"].pop("semantic_device_embedding_path", None)
    qc = cfg["query_config"]
    qc["group_key"] = "house"
    qc["context_sensors"] = list(sensors)
    qc["query_sensors"] = list(sensors)
    qc.pop("query_sensors_by_split", None)
    cfg["train"]["epochs"] = epochs
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    d = args.days
    splits = Path(f"{DATA_ROOT}/splits_d{d}")
    out_dir = ROOT / f"configs/paper_multihouse_d{d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))

    all_train = f"multi_all6_d{d}_train.csv"
    # 词表/统计用全年合并 train（30 天切片里 hh102:LS024 没出现过，会漏设备）；
    # 统计只含训练期，不碰 val/test。
    vocab_csv = "vocab_stats_all6_fullyear_train.csv"
    all_devs = devices_in(splits / vocab_csv)
    dev_by_house = {h: [x for x in all_devs if x.startswith(f"{h}:")] for h in HOUSES}
    print("devices per house:", {h: len(v) for h, v in dev_by_house.items()}, "total", len(all_devs))

    runs = []
    # joint all 6
    runs.append(make_config(base, "joint_all6", all_train, f"multi_all6_d{d}_val.csv", f"multi_all6_d{d}_test.csv",
                            vocab_csv, all_devs, "semantic", d, args.epochs,
                            "表1 列(2)：联合训含全部房屋；按 per-device 结果拆到各房屋。"))
    for h in HOUSES:
        single = [f"single_{h}_d{d}_{s}.csv" for s in ("train", "val", "test")]
        runs.append(make_config(base, f"single_{h}", *single, vocab_csv, dev_by_house[h], "semantic", d, args.epochs,
                                f"表1 列(1)：{h} 单独训（上限）。"))
        loo_train = f"multi_loo_{h}_d{d}_train.csv"
        loo_devs = sorted(sum((dev_by_house[x] for x in HOUSES if x != h), [])) + dev_by_house[h]
        runs.append(make_config(base, f"loo_{h}_semantic", loo_train, single[1], single[2], vocab_csv, loo_devs,
                                "semantic", d, args.epochs,
                                f"表1 列(3)：不含 {h} 联合训，{h} 零样本（语义 embedding）。"))
        runs.append(make_config(base, f"loo_{h}_learned", loo_train, single[1], single[2], vocab_csv, loo_devs,
                                "learned", d, args.epochs,
                                f"表1 列(4)：不含 {h} 联合训，{h} 零样本（ID embedding，下界）。"))

    lines = ["#!/usr/bin/env bash", "# 论文表 1 全套（按 run_lock 串行）。先跑 loo_*_semantic（主角），再上限/下界。",
             "set -uo pipefail", f"cd {ROOT}", f"LOG=/root/autodl-tmp/training_logs/paper_multihouse_d{d}; mkdir -p $LOG"]
    order = [r for r in runs if "_semantic" in r["control"]["subset"] and "loo_" in r["control"]["subset"]] + \
            [r for r in runs if "joint_all6" in r["control"]["subset"]] + \
            [r for r in runs if "single_" in r["control"]["subset"]] + \
            [r for r in runs if "_learned" in r["control"]["subset"]]
    for cfg in runs:
        name = cfg["control"]["subset"].split("-", 3)[-1]
        (out_dir / f"{name}.yml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    for cfg in order:
        name = cfg["control"]["subset"].split("-", 3)[-1]
        ckdir = cfg["checkpoint"]["dir"]
        lines.append(
            f"python src/train.py --config configs/paper_multihouse_d{d}/{name}.yml > $LOG/{name}.log 2>&1 "
            f"&& python src/eval_macro_nrmse.py --config configs/paper_multihouse_d{d}/{name}.yml "
            f"--checkpoint {ckdir}/checkpoints/best_model.pt --output {ckdir}/macro_nrmse.json >> $LOG/{name}.log 2>&1; "
            f"echo done {name}"
        )
    lines.append(f"python src/assemble_paper_table1.py --days {d}")
    sh = ROOT / f"run_paper_multihouse_d{d}.sh"
    sh.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sh.chmod(0o755)
    print(f"wrote {len(runs)} configs to {out_dir} and {sh}")


if __name__ == "__main__":
    main()
