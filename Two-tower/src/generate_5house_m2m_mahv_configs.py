"""Generate five-house M2M configs for MAHV (MAH with value in attention key).

MAHV = metadata_attention_hypernetwork with metadata_attn_use_value=True.
Key = device_embedding + relative_time + Linear(context_value).

Does not modify E3a / MAH (no-value) configs or training code.
"""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

from generate_5house_m2m_configs import DEVICE_SELECTION_NOTE, HOUSES, build_config, load_selected_devices


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP_NAME = "exp_5house_m2m_mahv_allsplits_20120720_20130725"
EXP_DIR = PROJECT_ROOT / "output" / EXP_NAME

MAHV_OVERRIDES = {
    "experiment_note": (
        "5-house M2M: MAHV metadata attention hypernetwork with value in key "
        "(time+device+value)."
    ),
    "model_overrides": {
        "query_decoder_mode": "metadata_attention_hypernetwork",
        "metadata_attn_use_value": True,
        "metadata_attn_concat_query": False,
        "metadata_attn_direct_score": True,
    },
}


def build_mahv_config(house: str, prefix: str, devices: list[str], seed: int = 2) -> dict:
    cfg = build_config(house, prefix, devices, model_name="E3a", seed=seed)
    run_name = f"{house}_MAHV_seed{seed}"
    cfg["checkpoint"]["dir"] = f"output/{EXP_NAME}/{run_name}"
    cfg["model"].update(MAHV_OVERRIDES["model_overrides"])
    cfg["experiment_note"] = (
        f"{MAHV_OVERRIDES['experiment_note']} Data={house}, {DEVICE_SELECTION_NOTE}; "
        "6h history -> 30m future; context cap32; query_per_device_cap=1; seed2."
    )
    return cfg


def main() -> None:
    devices_by_house = load_selected_devices()
    config_dir = EXP_DIR / "configs"
    log_dir = EXP_DIR / "logs"
    summary_dir = EXP_DIR / "summary"
    for path in (config_dir, log_dir, summary_dir):
        path.mkdir(parents=True, exist_ok=True)

    runs: list[tuple[str, Path]] = []
    for house, prefix in HOUSES.items():
        devices = devices_by_house[house]
        cfg = build_mahv_config(house, prefix, devices)
        run_name = f"{house}_MAHV_seed2"
        cfg_path = config_dir / f"{run_name}.yml"
        with cfg_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
        runs.append((run_name, cfg_path))

    manifest_path = EXP_DIR / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["run_name", "config", "house", "model", "query_devices"])
        for run_name, cfg_path in runs:
            house = run_name.split("_")[0]
            writer.writerow([run_name, cfg_path, house, "MAHV", len(devices_by_house[house])])

    run_script = EXP_DIR / "run_batch.sh"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /root/Smart-Home-Assistant-pushu/Two-tower",
        f"EXP_DIR={EXP_DIR}",
        "mkdir -p \"$EXP_DIR/logs\"",
        "",
    ]
    for run_name, cfg_path in runs:
        lines.extend(
            [
                f"echo '=== {run_name} start '$(date) '===' | tee -a \"$EXP_DIR/logs/batch_driver.log\"",
                (
                    f"python3 src/train.py --config {cfg_path} "
                    f">> \"$EXP_DIR/logs/{run_name}.log\" 2>&1"
                ),
                f"echo '=== {run_name} done '$(date) '===' | tee -a \"$EXP_DIR/logs/batch_driver.log\"",
                "",
            ]
        )
    run_script.write_text("\n".join(lines), encoding="utf-8")
    run_script.chmod(0o755)

    print(f"Wrote {len(runs)} MAHV configs to {config_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Run script: {run_script}")


if __name__ == "__main__":
    main()
