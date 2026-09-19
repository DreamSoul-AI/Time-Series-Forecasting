"""Generate hh105 uncapped O2O MAHV runs matched to the padding-fix TimeMixer-CT control.

Every setting is copied from the completed CT full run configs
(exp_timemixer_ct_hh105_o2o_paddingfix_lrpilot_20260714/full_selected_lr);
only the decoder is switched from `bias` to MAHV
(metadata_attention_hypernetwork with value-aware direct score).
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path("/root/Smart-Home-Assistant-pushu/Two-tower")
CT_CONFIG_DIR = (
    PROJECT_ROOT / "output" /
    "exp_timemixer_ct_hh105_o2o_paddingfix_lrpilot_20260714" /
    "full_selected_lr" / "configs"
)
EXP_ROOT = PROJECT_ROOT / "output" / "exp_mahv_hh105_o2o_paddingfix_20260717"

# Same longest-first order as the CT full run.
SENSOR_ORDER = (
    "LS019", "LS006", "LS018", "LS001", "LS007", "LS017", "LS015",
    "LS004", "LS014", "LS005", "LS012", "LS002", "LS003", "LS008", "LS010",
)

MAHV_MODEL_OVERRIDES = {
    "prediction_mode": "query_decoder",
    "query_decoder_delta_scale": 1.0,
    "query_mlp_hidden": 64,
    "query_mlp_layers": 2,
    "timemixer_decoder_scales": [0],
    "query_decoder_mode": "metadata_attention_hypernetwork",
    "metadata_attn_use_value": True,
    "metadata_attn_concat_query": False,
    "metadata_attn_direct_score": True,
}


def main():
    config_dir = EXP_ROOT / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    manifest_rows = []
    for sensor in SENSOR_ORDER:
        ct_path = CT_CONFIG_DIR / (
            f"timemixer_ct_paddingfix_hh105_o2o_{sensor}_lr3e-05_seed2.yml"
        )
        config = yaml.safe_load(ct_path.read_text(encoding="utf-8"))

        name = f"mahv_paddingfix_hh105_o2o_{sensor}_lr3e-05_seed2"
        output_path = EXP_ROOT / "runs" / name

        config["control"]["model_name"] = "dual_tower"
        config["control"]["subset"] = (
            f"hh105-20120720-20130725-{sensor}-o2o-uncapped-fp-"
            f"MAHV-paddingfix-lr3e-05"
        )
        # `timemixer_direct` is replaced by the query-decoder path with MAHV.
        config["model"].pop("prediction_mode", None)
        config["model"].update(MAHV_MODEL_OVERRIDES)
        config["checkpoint"]["dir"] = str(output_path)
        config["checkpoint"]["resume"] = False
        config["experiment_note"] = (
            "MAHV on hh105 full-precision O2O uncapped 6h-to-30min task, "
            "matched one-to-one with the padding-fix TimeMixer-CT control: "
            "same data, left-padded context, lr=3e-5, StepLR, batch64, seed2. "
            "Only the decoder differs (metadata_attention_hypernetwork, "
            "value-aware direct score)."
        )

        config_path = config_dir / f"{name}.yml"
        config_path.write_text(
            yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
        )
        entries.append((name, config_path, output_path))
        manifest_rows.append({
            "run_name": name,
            "sensor": sensor,
            "lr": 3e-5,
            "context_max_len": config["query_config"]["context_max_len"],
            "query_max_len": config["query_config"]["query_max_len"],
            "config": str(config_path),
            "output": str(output_path),
        })

    launcher_lines = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        f"cd {PROJECT_ROOT}",
        f"EXP_ROOT={EXP_ROOT}",
        'MAX_PARALLEL="${MAX_PARALLEL:-3}"',
        'MIN_FREE_GB="${MIN_FREE_GB:-4}"',
        'mkdir -p "$EXP_ROOT/logs/full" "$EXP_ROOT/status/full"',
        'DRIVER_LOG="$EXP_ROOT/logs/full_driver.log"',
        'echo "=== MAHV hh105 O2O start $(date), MAX_PARALLEL=$MAX_PARALLEL ==="'
        ' | tee -a "$DRIVER_LOG"',
        "",
        "run_one() {",
        '  local name="$1"',
        '  local config="$2"',
        '  local output="$3"',
        '  local log="$EXP_ROOT/logs/full/${name}.log"',
        '  local status="$EXP_ROOT/status/full/${name}.status"',
        '  if [[ -f "$output/training_summary.json" ]]; then',
        '    echo "SKIPPED_EXISTING $(date)" > "$status"',
        "    return 0",
        "  fi",
        "  local free_kb",
        '  free_kb=$(df --output=avail "$EXP_ROOT" | tail -n 1)',
        '  if (( free_kb < MIN_FREE_GB * 1024 * 1024 )); then',
        '    echo "BLOCKED_LOW_DISK $(date)" > "$status"',
        '    echo "=== $name blocked: less than ${MIN_FREE_GB}GB free ===" | tee -a "$DRIVER_LOG"',
        "    return 75",
        "  fi",
        '  echo "RUNNING $(date)" > "$status"',
        '  echo "=== $name start $(date) ===" | tee -a "$DRIVER_LOG"',
        '  python3 src/train.py --config "$config" --output_dir "$output" > "$log" 2>&1',
        "  local rc=$?",
        "  if [[ $rc -eq 0 ]]; then",
        '    echo "DONE $(date)" > "$status"',
        '    echo "=== $name done $(date) ===" | tee -a "$DRIVER_LOG"',
        "  else",
        '    echo "FAILED rc=$rc $(date)" > "$status"',
        '    echo "=== $name failed rc=$rc $(date) ===" | tee -a "$DRIVER_LOG"',
        "  fi",
        "  return $rc",
        "}",
        "",
    ]
    for name, config_path, output_path in entries:
        launcher_lines.append(
            f"run_one '{name}' '{config_path}' '{output_path}' &"
        )
        launcher_lines.append(
            'while [[ "$(jobs -pr | wc -l)" -ge "$MAX_PARALLEL" ]]; do'
        )
        launcher_lines.append("  wait -n || true")
        launcher_lines.append("done")
        launcher_lines.append("")
    launcher_lines.append("wait")
    launcher_lines.append(
        'echo "=== MAHV hh105 O2O finished $(date) ===" | tee -a "$DRIVER_LOG"'
    )

    launcher = EXP_ROOT / "run_mahv_full.sh"
    launcher.write_text("\n".join(launcher_lines) + "\n", encoding="utf-8")
    os.chmod(launcher, 0o755)

    csv_path = EXP_ROOT / "manifest.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "hh105 O2O uncapped full precision: previous 6h -> next 30min",
        "model": "MAHV (metadata_attention_hypernetwork, value-aware direct score)",
        "control_experiment": str(CT_CONFIG_DIR.parent),
        "lr": 3e-5,
        "seed": 2,
        "num_runs": len(entries),
        "launcher": str(launcher),
        "manifest_csv": str(csv_path),
    }
    (EXP_ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
