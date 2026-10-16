"""Prepare the current hh101 M2M MAHV history-window ablation.

The experiment keeps the current uncapped, full-precision, global-time-order,
left-padded M2M setup fixed and varies only the history window.  The existing
6h MSE run is reused as the reference; this generator creates the missing
1h/2h/4h runs and exact fixed tensor lengths for each window.
"""

from __future__ import annotations

import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from generate_6house_m2m_cap4_order_configs import HOUSES, SEED
from generate_6house_o2o_uncapped_configs import (
    DATA_DIR,
    NANOSECONDS_PER_SECOND,
    QUERY_SPAN_SEC,
    SPLITS,
    SplitEvents,
    load_split,
    selected_devices,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HOUSE = "hh101"
MODEL = "MAHV"
LOSS_TYPE = "mse"
HISTORY_HOURS = (1, 2, 4, 6)
NEW_RUN_HOURS = (1, 2, 4)
EXP_NAME = "exp_hh101_m2m_mahv_history_ablation_20260719"
EXP_DIR = PROJECT_ROOT / "output" / EXP_NAME
# The data volume currently has too little headroom for three prediction CSVs.
# Keep small manifests/logs in EXP_DIR and place new run artifacts on root.
RUN_OUTPUT_ROOT = Path("/root/hh101_m2m_mahv_history_ablation_runs_20260719")
PREFIX = HOUSES[HOUSE]

REFERENCE_EXP_DIR = (
    PROJECT_ROOT / "output" / "exp_hh101_m2m_mahv_uncapped_loss_ablation_20260718"
)
REFERENCE_RUN_NAME = "hh101_time_MAHV_uncapped_fp_mse_seed2"
REFERENCE_CONFIG = REFERENCE_EXP_DIR / "configs" / f"{REFERENCE_RUN_NAME}.yml"
REFERENCE_OUTPUT = REFERENCE_EXP_DIR / REFERENCE_RUN_NAME


def analyze_m2m_split_lengths(
    events: SplitEvents,
    devices: list[str],
    history_window_sec: int,
) -> dict[str, float | int]:
    """Return exact uncapped M2M lengths over valid CasasDataset anchors."""

    times = events.timestamps_ns
    sensors = events.sensors
    indices = np.arange(times.shape[0], dtype=np.int64)
    history_ns = int(history_window_sec) * NANOSECONDS_PER_SECOND
    future_ns = QUERY_SPAN_SEC * NANOSECONDS_PER_SECOND

    selected_mask = np.isin(sensors, np.asarray(devices, dtype=sensors.dtype))
    selected_indices = np.flatnonzero(selected_mask)
    selected_times = times[selected_indices]
    if selected_indices.size == 0:
        raise RuntimeError("No selected M2M events")

    # Match CasasDataset exactly: context is [t-history, anchor index), while
    # query is strictly after anchor time and includes t+query_span.
    context_left = np.searchsorted(selected_times, times - history_ns, side="left")
    context_right = np.searchsorted(selected_indices, indices, side="left")
    context_counts = context_right - context_left
    query_left = np.searchsorted(selected_times, times, side="right")
    query_right = np.searchsorted(selected_times, times + future_ns, side="right")
    query_counts = query_right - query_left

    valid = (
        (times >= times[0] + history_ns)
        & (times <= times[-1] - future_ns)
        & (context_counts >= 1)
        & (query_counts >= 1)
    )
    if not valid.any():
        raise RuntimeError(
            f"No valid M2M anchors for history_window_sec={history_window_sec}"
        )

    valid_context = context_counts[valid]
    valid_query = query_counts[valid]
    return {
        "anchors": int(valid.sum()),
        "context_max": int(valid_context.max()),
        "context_mean": float(valid_context.mean()),
        "context_p95": float(np.percentile(valid_context, 95)),
        "query_max": int(valid_query.max()),
        "query_mean": float(valid_query.mean()),
        "query_p95": float(np.percentile(valid_query, 95)),
    }


def build_config(
    template: dict,
    devices: list[str],
    history_hours: int,
    context_max_len: int,
    query_max_len: int,
) -> tuple[str, dict]:
    """Clone the validated 6h MSE config and change window-dependent fields."""

    run_name = (
        f"{HOUSE}_time_{MODEL}_m2m_hist{history_hours}h_"
        f"uncapped_fp_leftpad_{LOSS_TYPE}_seed{SEED}"
    )
    cfg = deepcopy(template)
    cfg["checkpoint"]["dir"] = str(RUN_OUTPUT_ROOT / run_name)
    cfg["checkpoint"]["resume"] = False
    cfg["control"]["subset"] = (
        f"{HOUSE}-20120720-20130725-{len(devices)}LS-m2m-"
        f"hist{history_hours}h-uncapped-full-precision-time-leftpad-{LOSS_TYPE}"
    )
    cfg["loss"]["regression_type"] = LOSS_TYPE

    cfg["model"]["context_max_len"] = int(context_max_len)
    cfg["model"]["pred_len"] = int(query_max_len)
    cfg["model"]["timemixer_pred_len"] = int(query_max_len)

    cfg["query_config"].update(
        {
            "context_max_len": int(context_max_len),
            "context_per_device_cap": None,
            "context_sensors": devices,
            "history_window_sec": int(history_hours * 3600),
            "per_device_event_order": "time",
            "query_max_len": int(query_max_len),
            "query_mode": "first",
            "query_per_device_cap": None,
            "query_sensors": devices,
            "query_span_sec": QUERY_SPAN_SEC,
        }
    )
    cfg["experiment_note"] = (
        f"hh101 single-house M2M MAHV history-window ablation on full-precision "
        f"timestamps. history={history_hours}h; query_span=30min; all events are "
        f"retained (no per-device caps); exact train/val/test maxima are "
        f"context_max_len={context_max_len} and query_max_len={query_max_len}; "
        f"global time order; context left padding; per-device train normalization; "
        f"MSE regression loss; batch64; seed{SEED}."
    )
    return run_name, cfg


def write_run_script(runs: list[tuple[str, Path]]) -> Path:
    path = EXP_DIR / "run_hh101_m2m_history_ablation.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"cd {PROJECT_ROOT}",
        f"EXP_DIR={EXP_DIR}",
        f"RUN_OUTPUT_ROOT={RUN_OUTPUT_ROOT}",
        'MAX_PARALLEL="${MAX_PARALLEL:-2}"',
        'MIN_FREE_GB="${MIN_FREE_GB:-5}"',
        'mkdir -p "$EXP_DIR/logs" "$EXP_DIR/status" "$RUN_OUTPUT_ROOT"',
        "export OMP_NUM_THREADS=8",
        "export MKL_NUM_THREADS=8",
        "export PYTHONUNBUFFERED=1",
        'DRIVER_LOG="$EXP_DIR/logs/batch_driver.log"',
        'if ! python3 -c \'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)\'; then',
        '  echo "CUDA is unavailable; refusing to start the history ablation on CPU."',
        "  exit 2",
        "fi",
        'echo "=== batch start $(date), MAX_PARALLEL=$MAX_PARALLEL ===" | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local run_name="$1"',
        '  local cfg_path="$2"',
        '  local output_dir="$RUN_OUTPUT_ROOT/$run_name"',
        '  local log_path="$EXP_DIR/logs/${run_name}.log"',
        '  local status_path="$EXP_DIR/status/${run_name}.status"',
        '  if [[ -f "$output_dir/training_summary.json" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status_path"',
        "    return 0",
        "  fi",
        '  local free_kb',
        '  free_kb=$(df --output=avail "$RUN_OUTPUT_ROOT" | tail -n 1)',
        '  if (( free_kb < MIN_FREE_GB * 1024 * 1024 )); then',
        '    echo "BLOCKED_LOW_DISK $(date)" > "$status_path"',
        "    return 75",
        "  fi",
        '  echo "RUNNING $(date)" > "$status_path"',
        '  echo "=== $run_name start $(date) ===" | tee -a "$DRIVER_LOG"',
        '  python3 src/train.py --config "$cfg_path" --output_dir "$output_dir" >> "$log_path" 2>&1',
        "  local rc=$?",
        "  if [[ $rc -eq 0 ]]; then",
        '    echo "DONE $(date)" > "$status_path"',
        "  else",
        '    echo "FAILED rc=$rc $(date)" > "$status_path"',
        "  fi",
        '  echo "=== $run_name finish rc=$rc $(date) ===" | tee -a "$DRIVER_LOG"',
        "  return $rc",
        "}",
        "",
    ]
    for run_name, cfg_path in runs:
        lines.extend(
            [
                f"run_one {run_name!r} {str(cfg_path)!r} &",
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
            "python3 src/summarize_hh101_m2m_history_ablation.py --allow-missing",
            'echo "=== batch finish $(date) ===" | tee -a "$DRIVER_LOG"',
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)
    return path


def main() -> None:
    if not REFERENCE_CONFIG.exists():
        raise FileNotFoundError(f"Missing validated 6h template: {REFERENCE_CONFIG}")
    for split in SPLITS:
        split_path = DATA_DIR / f"{PREFIX}_{split}.csv"
        if not split_path.exists():
            raise FileNotFoundError(split_path)

    with REFERENCE_CONFIG.open(encoding="utf-8") as fh:
        template = yaml.safe_load(fh)
    if template.get("loss", {}).get("regression_type") != LOSS_TYPE:
        raise ValueError("The reference config is not the expected MSE run")

    split_events = {
        split: load_split(DATA_DIR / f"{PREFIX}_{split}.csv") for split in SPLITS
    }
    devices = selected_devices(split_events)
    expected_devices = list(template["query_config"]["query_sensors"])
    if devices != expected_devices:
        raise ValueError(
            f"Selected sensors differ from the validated 6h config: "
            f"data={devices}, config={expected_devices}"
        )
    selected_set = set(devices)
    for split, events in split_events.items():
        unexpected = sorted(set(events.sensors.tolist()) - selected_set)
        if unexpected:
            raise ValueError(
                f"{split} contains events outside the validated M2M sensor pool: "
                f"{unexpected}"
            )

    for subdir in ("configs", "logs", "status"):
        (EXP_DIR / subdir).mkdir(parents=True, exist_ok=True)

    stats_rows: list[dict] = []
    manifest_rows: list[dict] = []
    runs: list[tuple[str, Path]] = []
    for history_hours in HISTORY_HOURS:
        split_stats = {
            split: analyze_m2m_split_lengths(
                split_events[split], devices, history_hours * 3600
            )
            for split in SPLITS
        }
        context_max_len = max(
            int(split_stats[split]["context_max"]) for split in SPLITS
        )
        query_max_len = max(
            int(split_stats[split]["query_max"]) for split in SPLITS
        )

        row: dict[str, float | int] = {"history_hours": history_hours}
        for split in SPLITS:
            for key, value in split_stats[split].items():
                row[f"{split}_{key}"] = value
        row["context_max_len"] = context_max_len
        row["query_max_len"] = query_max_len
        row["padded_pair_tokens"] = context_max_len * query_max_len
        stats_rows.append(row)

        if history_hours == 6:
            if context_max_len != int(template["model"]["context_max_len"]):
                raise ValueError("Recomputed 6h context_max_len differs from the reference")
            if query_max_len != int(template["model"]["pred_len"]):
                raise ValueError("Recomputed 6h query_max_len differs from the reference")
            manifest_rows.append(
                {
                    "history_hours": history_hours,
                    "run_name": REFERENCE_RUN_NAME,
                    "config": str(REFERENCE_CONFIG),
                    "output_dir": str(REFERENCE_OUTPUT),
                    "source": "reused_existing_6h_mse",
                    "scheduled": 0,
                    "context_max_len": context_max_len,
                    "query_max_len": query_max_len,
                }
            )
            continue

        if history_hours not in NEW_RUN_HOURS:
            raise ValueError(f"No scheduling policy for history_hours={history_hours}")

        run_name, cfg = build_config(
            template,
            devices,
            history_hours,
            context_max_len,
            query_max_len,
        )
        cfg_path = EXP_DIR / "configs" / f"{run_name}.yml"
        with cfg_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
        runs.append((run_name, cfg_path))
        manifest_rows.append(
            {
                "history_hours": history_hours,
                "run_name": run_name,
                "config": str(cfg_path),
                "output_dir": str(RUN_OUTPUT_ROOT / run_name),
                "source": "new_history_ablation",
                "scheduled": 1,
                "context_max_len": context_max_len,
                "query_max_len": query_max_len,
            }
        )

    stats_path = EXP_DIR / "m2m_length_stats.csv"
    with stats_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(stats_rows[0]))
        writer.writeheader()
        writer.writerows(stats_rows)

    manifest_path = EXP_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(sorted(manifest_rows, key=lambda item: item["history_hours"]))

    run_script = write_run_script(runs)
    print(f"Generated {len(runs)} new configs in {EXP_DIR}")
    print(f"Reused 6h reference: {REFERENCE_OUTPUT}")
    print(f"Length stats: {stats_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Batch: {run_script}")


if __name__ == "__main__":
    main()
