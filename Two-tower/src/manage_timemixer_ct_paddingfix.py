"""Generate and summarize the hh105 TimeMixer-CT padding-fix LR pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml

from manage_tslib_hh105_o2o import (
    PROJECT_ROOT,
    SENSORS as ALL_SENSORS,
    current_timemixer_config,
    launcher_text,
    load_hh105_lengths,
)


DEFAULT_EXP_ROOT = (
    PROJECT_ROOT / "output" /
    "exp_timemixer_ct_hh105_o2o_paddingfix_lrpilot_20260714"
)
PILOT_SENSORS = ("LS008", "LS001", "LS019")
PILOT_LRS = (8e-6, 3e-5)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=("generate", "summarize", "generate-full"),
    )
    parser.add_argument("--exp-root", type=Path, default=DEFAULT_EXP_ROOT)
    return parser.parse_args()


def lr_slug(lr: float) -> str:
    return f"{lr:.0e}".replace("+", "")


def run_name(sensor: str, lr: float) -> str:
    return f"timemixer_ct_paddingfix_hh105_o2o_{sensor}_lr{lr_slug(lr)}_seed2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generate(exp_root: Path):
    exp_root = exp_root.resolve()
    lengths_by_sensor = load_hh105_lengths()
    config_dir = exp_root / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    manifest_rows = []
    for lr in PILOT_LRS:
        for sensor in PILOT_SENSORS:
            lengths = lengths_by_sensor[sensor]
            name = run_name(sensor, lr)
            config = current_timemixer_config(sensor, lengths, exp_root)
            output_path = exp_root / "runs" / name
            config["control"]["subset"] = (
                f"hh105-20120720-20130725-{sensor}-o2o-uncapped-fp-"
                f"TimeMixer-CT-paddingfix-lr{lr_slug(lr)}"
            )
            config["optimizer"]["lr"] = float(lr)
            config["checkpoint"]["dir"] = str(output_path)
            config["checkpoint"]["resume"] = False
            config["experiment_note"] = (
                "TimeMixer-CT padding-fix LR pilot on hh105 full-precision O2O "
                "uncapped 6h-to-30min task. Context is left-padded while query "
                "and target remain right-padded. LR is selected only by mean "
                "best validation RMSE over LS008, LS001, and LS019; seed2."
            )
            config_path = config_dir / f"{name}.yml"
            config_path.write_text(
                yaml.safe_dump(config, sort_keys=False),
                encoding="utf-8",
            )
            entries.append((name, config_path, output_path))
            manifest_rows.append({
                "run_name": name,
                "sensor": sensor,
                "lr": float(lr),
                "context_max_len": int(lengths["context_max_len"]),
                "query_max_len": int(lengths["query_max_len"]),
                "train_samples": int(lengths["train_samples"]),
                "val_samples": int(lengths["val_samples"]),
                "test_samples": int(lengths["test_samples"]),
                "config": str(config_path),
                "output": str(output_path),
            })

    launcher = exp_root / "run_lr_pilot.sh"
    launch_body = launcher_text(entries, exp_root)
    launch_body += (
        "\npython3 src/manage_timemixer_ct_paddingfix.py summarize "
        '--exp-root "$EXP_ROOT" | tee -a "$DRIVER_LOG"\n'
    )
    launcher.write_text(launch_body, encoding="utf-8")
    os.chmod(launcher, 0o755)

    csv_path = exp_root / "pilot_manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    code_paths = (
        PROJECT_ROOT / "src" / "casas" / "data_module.py",
        PROJECT_ROOT / "src" / "casas" / "single_device_dataset.py",
        PROJECT_ROOT / "src" / "casas" / "dataset.py",
        PROJECT_ROOT.parent / "src" / "model" / "timemixer.py",
    )
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "hh105 O2O uncapped full precision: previous 6h -> next 30min",
        "model": "TimeMixer-CT with context-left-padding fix",
        "sensors": list(PILOT_SENSORS),
        "learning_rates": list(PILOT_LRS),
        "selection": "minimum mean best validation RMSE across the three sensors",
        "seed": 2,
        "num_runs": len(entries),
        "launcher": str(launcher),
        "manifest_csv": str(csv_path),
        "code_sha256": {str(path): sha256(path) for path in code_paths},
    }
    (exp_root / "pilot_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))


def summarize(exp_root: Path) -> int:
    exp_root = exp_root.resolve()
    rows = []
    missing = []
    for lr in PILOT_LRS:
        for sensor in PILOT_SENSORS:
            name = run_name(sensor, lr)
            summary_path = exp_root / "runs" / name / "training_summary.json"
            if not summary_path.exists():
                missing.append(str(summary_path))
                continue
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            rows.append({
                "lr": float(lr),
                "sensor": sensor,
                "best_val_rmse": float(summary["best_val_rmse"]),
                "best_epoch": int(summary["best_epoch"]),
                "summary": str(summary_path),
            })

    if missing:
        print(json.dumps({"status": "incomplete", "missing": missing}, indent=2))
        return 1

    per_lr = []
    for lr in PILOT_LRS:
        lr_rows = [row for row in rows if row["lr"] == float(lr)]
        per_lr.append({
            "lr": float(lr),
            "mean_best_val_rmse": sum(row["best_val_rmse"] for row in lr_rows) / len(lr_rows),
            "devices": {
                row["sensor"]: {
                    "best_val_rmse": row["best_val_rmse"],
                    "best_epoch": row["best_epoch"],
                }
                for row in lr_rows
            },
        })
    winner = min(per_lr, key=lambda row: row["mean_best_val_rmse"])
    result = {
        "status": "complete",
        "selection_metric": "mean best validation RMSE",
        "results": per_lr,
        "selected_lr": winner["lr"],
    }
    (exp_root / "lr_selection_summary.json").write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 0

def generate_full(exp_root: Path):
    exp_root = exp_root.resolve()
    selection_path = exp_root / "lr_selection_summary.json"
    if not selection_path.exists():
        raise FileNotFoundError(f"Missing completed LR selection: {selection_path}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection.get("status") != "complete":
        raise RuntimeError(f"LR selection is not complete: {selection}")
    selected_lr = float(selection["selected_lr"])

    lengths_by_sensor = load_hh105_lengths()
    full_root = exp_root / "full_selected_lr"
    config_dir = full_root / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    sensor_order = sorted(
        ALL_SENSORS,
        key=lambda sensor: int(lengths_by_sensor[sensor]["padded_pair_tokens"]),
        reverse=True,
    )

    entries = []
    manifest_rows = []
    for sensor in sensor_order:
        lengths = lengths_by_sensor[sensor]
        name = run_name(sensor, selected_lr)
        config = current_timemixer_config(sensor, lengths, full_root)
        output_path = full_root / "runs" / name
        config["control"]["subset"] = (
            f"hh105-20120720-20130725-{sensor}-o2o-uncapped-fp-"
            f"TimeMixer-CT-paddingfix-selected-lr{lr_slug(selected_lr)}"
        )
        config["optimizer"]["lr"] = selected_lr
        config["checkpoint"]["dir"] = str(output_path)
        config["checkpoint"]["resume"] = False
        config["experiment_note"] = (
            "TimeMixer-CT padding-fix full hh105 seed2 run. One global LR was "
            "selected only by mean best validation RMSE over the predeclared "
            "LS008, LS001, and LS019 pilot devices. Context is left-padded; "
            "query and target remain right-padded."
        )
        config_path = config_dir / f"{name}.yml"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        entries.append((name, config_path, output_path))
        manifest_rows.append({
            "run_name": name,
            "sensor": sensor,
            "selected_lr": selected_lr,
            "context_max_len": int(lengths["context_max_len"]),
            "query_max_len": int(lengths["query_max_len"]),
            "train_samples": int(lengths["train_samples"]),
            "val_samples": int(lengths["val_samples"]),
            "test_samples": int(lengths["test_samples"]),
            "config": str(config_path),
            "output": str(output_path),
        })

    launcher = full_root / "run_full_selected_lr.sh"
    launcher.write_text(launcher_text(entries, full_root), encoding="utf-8")
    os.chmod(launcher, 0o755)

    csv_path = full_root / "full_manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "hh105 O2O uncapped full precision: previous 6h -> next 30min",
        "model": "TimeMixer-CT with context-left-padding fix",
        "selected_lr": selected_lr,
        "selection_source": str(selection_path),
        "selection_metric": selection["selection_metric"],
        "sensor_order": sensor_order,
        "seed": 2,
        "num_runs": len(entries),
        "max_parallel_recommended": 3,
        "launcher": str(launcher),
        "manifest_csv": str(csv_path),
    }
    (full_root / "full_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))



def main():
    args = parse_args()
    if args.action == "generate":
        generate(args.exp_root)
        return
    if args.action == "summarize":
        raise SystemExit(summarize(args.exp_root))
    if args.action == "generate-full":
        generate_full(args.exp_root)
        return
    raise ValueError(f"Unsupported action: {args.action}")


if __name__ == "__main__":
    main()
