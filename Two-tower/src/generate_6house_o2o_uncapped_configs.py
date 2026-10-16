"""Generate full-precision, uncapped O2O configs for MAHV and ST.

Each target sensor gets its own fixed context/query tensor sizes.  The sizes are
the exact maxima over valid O2O anchors in train, validation, and test:

* context: all target-sensor events in the previous six hours;
* query: all target-sensor events in the next 30 minutes;
* anchors: the same selected-sensor context pool used by the O2O task adapter.

This is intentionally a separate experiment generator.  Existing cap32/cap4
configs and their outputs are left untouched.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import generate_6house_m2o_o2o_cap4_order_configs as dual_gen
import generate_6house_st_m2o_o2o_cap4_order_configs as st_gen
from generate_6house_m2m_cap4_order_configs import HOUSES, SEED


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path("/root/autodl-tmp/casas_hh_ls_20120720_20130725_full_precision/splits")
EXP_NAME = "exp_6house_o2o_uncapped_full_precision_20120720_20130725"
EXP_DIR = PROJECT_ROOT / "output" / EXP_NAME

HISTORY_WINDOW_SEC = 6 * 60 * 60
QUERY_SPAN_SEC = 30 * 60
NANOSECONDS_PER_SECOND = 1_000_000_000
BATCH_SIZE = 64
MODELS = ("MAHV", "ST")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitEvents:
    timestamps_ns: np.ndarray
    sensors: np.ndarray


def safe_name(value: str) -> str:
    return str(value).replace("/", "_").replace(":", "_")


def parse_datetime(values: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(values, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(values)


def load_split(path: Path) -> SplitEvents:
    df = pd.read_csv(path, usecols=["ts", "d_name"])
    parsed = parse_datetime(df["ts"])
    if parsed.isna().any():
        raise ValueError(f"Unparseable timestamps in {path}: {int(parsed.isna().sum())}")

    # Match CasasDataset: timestamp first, original row order for exact ties.
    df = (
        df.assign(_ts=parsed, _order=np.arange(len(df), dtype=np.int64))
        .sort_values(["_ts", "_order"], kind="mergesort")
        .reset_index(drop=True)
    )
    timestamps_ns = (
        df["_ts"].to_numpy(dtype="datetime64[ns]").astype(np.int64, copy=False)
    )
    if timestamps_ns.size > 1 and np.diff(timestamps_ns).min() < 0:
        raise AssertionError(f"Timestamps are not sorted in {path}")
    sensors = df["d_name"].astype(str).to_numpy()
    return SplitEvents(timestamps_ns=timestamps_ns, sensors=sensors)


def selected_devices(split_events: dict[str, SplitEvents]) -> list[str]:
    present = [set(events.sensors.tolist()) for events in split_events.values()]
    devices = sorted(set.intersection(*present))
    if not devices:
        raise RuntimeError("No sensors are present in train, validation, and test")
    return devices


def analyze_split_lengths(
    events: SplitEvents,
    devices: list[str],
) -> dict[str, dict[str, float | int]]:
    """Vectorized equivalent of uncapped CasasDataset O2O length selection."""
    times = events.timestamps_ns
    sensors = events.sensors
    indices = np.arange(times.shape[0], dtype=np.int64)
    history_ns = HISTORY_WINDOW_SEC * NANOSECONDS_PER_SECOND
    future_ns = QUERY_SPAN_SEC * NANOSECONDS_PER_SECOND

    selected_mask = np.isin(sensors, np.asarray(devices, dtype=sensors.dtype))
    selected_indices = np.flatnonzero(selected_mask)
    selected_times = times[selected_indices]

    # Context uses [anchor_time - history, anchor_index), so exact timestamp
    # ties before the anchor remain valid context events.
    selected_left = np.searchsorted(selected_times, times - history_ns, side="left")
    selected_right = np.searchsorted(selected_indices, indices, side="left")
    has_selected_context = (selected_right - selected_left) > 0

    base_valid = (
        (times >= times[0] + history_ns)
        & (times <= times[-1] - future_ns)
        & has_selected_context
    )

    result: dict[str, dict[str, float | int]] = {}
    for sensor in devices:
        target_indices = np.flatnonzero(sensors == sensor)
        target_times = times[target_indices]

        query_left = np.searchsorted(target_times, times, side="right")
        query_right = np.searchsorted(target_times, times + future_ns, side="right")
        query_counts = query_right - query_left
        valid = base_valid & (query_counts >= 1)
        if not valid.any():
            raise RuntimeError(f"No valid O2O anchors for {sensor}")

        context_left = np.searchsorted(target_times, times - history_ns, side="left")
        context_right = np.searchsorted(target_indices, indices, side="left")
        context_counts = context_right - context_left
        valid_context = context_counts[valid]
        valid_query = query_counts[valid]

        result[sensor] = {
            "anchors": int(valid.sum()),
            "context_max": int(valid_context.max()),
            "context_mean": float(valid_context.mean()),
            "context_p95": float(np.percentile(valid_context, 95)),
            "query_max": int(valid_query.max()),
            "query_mean": float(valid_query.mean()),
            "query_p95": float(np.percentile(valid_query, 95)),
        }
    return result


def analyze_all_houses() -> tuple[dict[str, list[str]], list[dict]]:
    devices_by_house: dict[str, list[str]] = {}
    rows: list[dict] = []

    for house, prefix in HOUSES.items():
        split_events = {
            split: load_split(DATA_DIR / f"{prefix}_{split}.csv")
            for split in SPLITS
        }
        devices = selected_devices(split_events)
        devices_by_house[house] = devices
        split_stats = {
            split: analyze_split_lengths(split_events[split], devices)
            for split in SPLITS
        }

        for sensor in devices:
            row = {"house": house, "target_sensor": sensor}
            for split in SPLITS:
                stats = split_stats[split][sensor]
                for key, value in stats.items():
                    row[f"{split}_{key}"] = value
            row["context_max_len"] = max(
                int(split_stats[split][sensor]["context_max"])
                for split in SPLITS
            )
            row["query_max_len"] = max(
                int(split_stats[split][sensor]["query_max"])
                for split in SPLITS
            )
            row["padded_pair_tokens"] = (
                int(row["context_max_len"]) * int(row["query_max_len"])
            )
            rows.append(row)

    return devices_by_house, rows


def build_config(
    model_name: str,
    house: str,
    prefix: str,
    devices: list[str],
    target_sensor: str,
    context_max_len: int,
    query_max_len: int,
) -> tuple[str, dict]:
    target_label = safe_name(target_sensor)
    run_name = (
        f"{house}_time_{model_name}_o2o_{target_label}_nocap_fp_seed{SEED}"
    )

    if model_name == "MAHV":
        cfg = dual_gen.build_config(
            task_mode="o2o",
            house=house,
            prefix=prefix,
            devices=devices,
            target_sensor=target_sensor,
            model_name="MAHV",
            order_label="time",
            order_value="time",
        )
        cfg["model"]["context_max_len"] = context_max_len
        cfg["model"]["pred_len"] = query_max_len
        cfg["model"]["timemixer_pred_len"] = query_max_len
    elif model_name == "ST":
        cfg = st_gen.build_config(
            task_mode="o2o",
            house=house,
            prefix=prefix,
            devices=devices,
            target_sensor=target_sensor,
            order_label="time",
            order_value="time",
        )
        cfg["timemixer"]["seq_len"] = context_max_len
        cfg["timemixer"]["pred_len"] = query_max_len
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    cfg["checkpoint"]["dir"] = f"output/{EXP_NAME}/{run_name}"
    cfg["control"]["batch_size"] = BATCH_SIZE
    cfg["control"]["subset"] = (
        f"{house}-20120720-20130725-{len(devices)}LS-o2o-{target_label}-"
        "uncapped-full-precision-time"
    )
    cfg["dataset"]["batch_size"] = BATCH_SIZE
    cfg["dataset"]["data_dir"] = str(DATA_DIR)
    cfg["query_config"].update(
        {
            "context_max_len": context_max_len,
            "context_per_device_cap": None,
            "history_window_sec": HISTORY_WINDOW_SEC,
            "per_device_event_order": "time",
            "query_max_len": query_max_len,
            "query_mode": "first",
            "query_per_device_cap": None,
            "query_span_sec": QUERY_SPAN_SEC,
        }
    )
    cfg["experiment_note"] = (
        f"6-house single-house O2O uncapped full-precision timestamp run. "
        f"Model={model_name}; data={house}; target={target_sensor}; selected sensors "
        f"must occur in train/val/test; all target events from the previous 6h and "
        f"next 30min are retained; context_max_len={context_max_len}; "
        f"query_max_len={query_max_len}; global time order; per-device train "
        f"normalization; seed{SEED}. The full-precision hh106 source retains one "
        f"valid mixed-format LS017 row omitted by the legacy timestamp parser."
    )
    return run_name, cfg


def write_run_script(
    path: Path,
    runs: list[tuple[str, Path, str]],
    default_parallel: int,
) -> None:
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"cd {PROJECT_ROOT}",
        f"EXP_DIR={EXP_DIR}",
        f'MAX_PARALLEL="${{MAX_PARALLEL:-{default_parallel}}}"',
        'MIN_FREE_GB="${MIN_FREE_GB:-2}"',
        'mkdir -p "$EXP_DIR/logs" "$EXP_DIR/status"',
        'DRIVER_LOG="$EXP_DIR/logs/' + path.stem + '.log"',
        'echo "=== batch start $(date), MAX_PARALLEL=$MAX_PARALLEL ===" | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local run_name="$1"',
        '  local cfg_path="$2"',
        '  local model_name="$3"',
        '  local log_path="$EXP_DIR/logs/${run_name}.log"',
        '  local status_path="$EXP_DIR/status/${run_name}.status"',
        '  local output_dir="$EXP_DIR/$run_name"',
        '  local summary_path="$output_dir/training_summary.json"',
        '  if [[ -f "$summary_path" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status_path"',
        "    return 0",
        "  fi",
        '  local free_kb',
        '  free_kb=$(df --output=avail "$EXP_DIR" | tail -n 1)',
        '  if (( free_kb < MIN_FREE_GB * 1024 * 1024 )); then',
        '    echo "BLOCKED_LOW_DISK $(date)" > "$status_path"',
        '    echo "=== $run_name blocked: less than ${MIN_FREE_GB}GB free ===" | tee -a "$DRIVER_LOG"',
        "    return 75",
        "  fi",
        '  echo "RUNNING $(date)" > "$status_path"',
        '  echo "=== $run_name start $(date) ===" | tee -a "$DRIVER_LOG"',
        '  if [[ "$model_name" == "ST" ]]; then',
        '    python3 src/train_timemixer.py --config "$cfg_path" --output_dir "$output_dir" >> "$log_path" 2>&1',
        "  else",
        '    python3 src/train.py --config "$cfg_path" --output_dir "$output_dir" >> "$log_path" 2>&1',
        "  fi",
        "  local rc=$?",
        "  if [[ $rc -eq 0 ]]; then",
        '    echo "DONE $(date)" > "$status_path"',
        '    echo "=== $run_name done $(date) ===" | tee -a "$DRIVER_LOG"',
        "  else",
        '    echo "FAILED rc=$rc $(date)" > "$status_path"',
        '    echo "=== $run_name failed rc=$rc $(date) ===" | tee -a "$DRIVER_LOG"',
        "  fi",
        "  return $rc",
        "}",
        "",
    ]
    for run_name, cfg_path, model_name in runs:
        lines.extend(
            [
                f"run_one {run_name!r} {str(cfg_path)!r} {model_name!r} &",
                'while [[ "$(jobs -pr | wc -l)" -ge "$MAX_PARALLEL" ]]; do',
                "  wait -n || true",
                "done",
                "",
            ]
        )
    lines.extend(
        [
            'while [[ "$(jobs -pr | wc -l)" -gt 0 ]]; do',
            "  wait -n || true",
            "done",
            'echo "=== batch finish $(date) ===" | tee -a "$DRIVER_LOG"',
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)


def main() -> None:
    for path in (EXP_DIR / "configs", EXP_DIR / "logs", EXP_DIR / "status"):
        path.mkdir(parents=True, exist_ok=True)

    devices_by_house, stats_rows = analyze_all_houses()
    stats_path = EXP_DIR / "o2o_length_stats.csv"
    with stats_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(stats_rows[0]))
        writer.writeheader()
        writer.writerows(stats_rows)

    stats_lookup = {
        (row["house"], row["target_sensor"]): row
        for row in stats_rows
    }
    runs_by_model: dict[str, list[tuple[str, Path, str]]] = {
        model: [] for model in MODELS
    }
    manifest_rows = []
    for house, prefix in HOUSES.items():
        devices = devices_by_house[house]
        for target_sensor in devices:
            stats = stats_lookup[(house, target_sensor)]
            context_max_len = int(stats["context_max_len"])
            query_max_len = int(stats["query_max_len"])
            for model_name in MODELS:
                run_name, cfg = build_config(
                    model_name=model_name,
                    house=house,
                    prefix=prefix,
                    devices=devices,
                    target_sensor=target_sensor,
                    context_max_len=context_max_len,
                    query_max_len=query_max_len,
                )
                cfg_path = EXP_DIR / "configs" / f"{run_name}.yml"
                with cfg_path.open("w", encoding="utf-8") as fh:
                    yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
                runs_by_model[model_name].append((run_name, cfg_path, model_name))
                manifest_rows.append(
                    {
                        "run_name": run_name,
                        "config": cfg_path,
                        "model": model_name,
                        "task": "o2o",
                        "house": house,
                        "target_sensor": target_sensor,
                        "selected_devices": len(devices),
                        "context_max_len": context_max_len,
                        "query_max_len": query_max_len,
                        "padded_pair_tokens": int(stats["padded_pair_tokens"]),
                        "batch_size": BATCH_SIZE,
                        "cap_mode": "uncapped",
                        "timestamp_mode": "full_precision",
                    }
                )

    manifest_path = EXP_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Probe the largest padded QxL shape, then use separate model scripts so ST
    # can be launched later without regenerating or touching MAHV results.
    probe_stats = max(stats_rows, key=lambda row: int(row["padded_pair_tokens"]))
    probe_key = (probe_stats["house"], probe_stats["target_sensor"])
    probe_run = next(
        run
        for run in runs_by_model["MAHV"]
        if run[0].startswith(f"{probe_key[0]}_time_MAHV_o2o_{probe_key[1]}_")
    )
    remaining_mahv = [run for run in runs_by_model["MAHV"] if run != probe_run]

    write_run_script(EXP_DIR / "run_mahv_probe.sh", [probe_run], default_parallel=1)
    write_run_script(
        EXP_DIR / "run_mahv_remaining.sh",
        remaining_mahv,
        default_parallel=1,
    )
    write_run_script(EXP_DIR / "run_st_batch.sh", runs_by_model["ST"], default_parallel=1)

    print(f"Data: {DATA_DIR}")
    print(f"Length stats: {stats_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Configs: {len(manifest_rows)} ({len(stats_rows)} sensors x {len(MODELS)} models)")
    for house, devices in devices_by_house.items():
        print(f"  {house}: {len(devices)} sensors")
    print(
        "Probe: "
        f"{probe_run[0]} context={probe_stats['context_max_len']} "
        f"query={probe_stats['query_max_len']} "
        f"QxL={probe_stats['padded_pair_tokens']}"
    )


if __name__ == "__main__":
    main()
