"""Generate hh101 MAHV O2O uncapped configs for history-window ablation."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

import generate_6house_o2o_uncapped_configs as base_gen
from generate_6house_m2m_cap4_order_configs import HOUSES, SEED


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP_NAME = "exp_hh101_o2o_mahv_hist_ablation_20120720_20130725"
EXP_DIR = PROJECT_ROOT / "output" / EXP_NAME
HOUSE = "hh101"
MODEL = "MAHV"
HISTORY_HOURS = (4, 2, 1)


def main() -> None:
    for sub in ("configs", "logs", "status"):
        (EXP_DIR / sub).mkdir(parents=True, exist_ok=True)

    prefix = HOUSES[HOUSE]
    split_events = {
        split: base_gen.load_split(base_gen.DATA_DIR / f"{prefix}_{split}.csv")
        for split in base_gen.SPLITS
    }
    devices = base_gen.selected_devices(split_events)

    manifest_rows = []
    run_rows: list[tuple[str, Path, str]] = []

    for hours in HISTORY_HOURS:
        base_gen.HISTORY_WINDOW_SEC = hours * 3600
        split_stats = {
            split: base_gen.analyze_split_lengths(split_events[split], devices)
            for split in base_gen.SPLITS
        }
        hist_tag = f"hist{hours}h"

        for target_sensor in devices:
            context_max_len = max(
                int(split_stats[split][target_sensor]["context_max"])
                for split in base_gen.SPLITS
            )
            query_max_len = max(
                int(split_stats[split][target_sensor]["query_max"])
                for split in base_gen.SPLITS
            )
            run_name, cfg = base_gen.build_config(
                model_name=MODEL,
                house=HOUSE,
                prefix=prefix,
                devices=devices,
                target_sensor=target_sensor,
                context_max_len=context_max_len,
                query_max_len=query_max_len,
            )
            run_name = run_name.replace("_nocap_fp_", f"_{hist_tag}_nocap_fp_")
            cfg["checkpoint"]["dir"] = f"output/{EXP_NAME}/{run_name}"
            cfg["control"]["subset"] = (
                f"{HOUSE}-20120720-20130725-{len(devices)}LS-o2o-"
                f"{target_sensor}-{hist_tag}-uncapped-full-precision-time"
            )
            cfg["query_config"]["history_window_sec"] = hours * 3600
            cfg["experiment_note"] = (
                f"hh101 O2O uncapped full-precision history ablation. "
                f"Model={MODEL}; target={target_sensor}; history_window={hours}h; "
                f"query_span=30min; context_max_len={context_max_len}; "
                f"query_max_len={query_max_len}; seed{SEED}."
            )

            cfg_path = EXP_DIR / "configs" / f"{run_name}.yml"
            with cfg_path.open("w", encoding="utf-8") as fh:
                yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
            run_rows.append((run_name, cfg_path, MODEL))
            manifest_rows.append(
                {
                    "run_name": run_name,
                    "config": str(cfg_path),
                    "house": HOUSE,
                    "target_sensor": target_sensor,
                    "history_hours": hours,
                    "context_max_len": context_max_len,
                    "query_max_len": query_max_len,
                }
            )

    manifest_path = EXP_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    batch_path = EXP_DIR / "run_hh101_hist_ablation.sh"
    base_gen.write_run_script(batch_path, run_rows, default_parallel=2)
    batch_text = batch_path.read_text(encoding="utf-8").replace(
        f"EXP_DIR={base_gen.EXP_DIR}",
        f"EXP_DIR={EXP_DIR}",
    )
    batch_path.write_text(batch_text, encoding="utf-8")
    batch_path.chmod(0o755)

    print(f"Generated {len(run_rows)} configs in {EXP_DIR}")
    print(f"Manifest: {manifest_path}")
    print(f"Batch: {batch_path}")


if __name__ == "__main__":
    main()
