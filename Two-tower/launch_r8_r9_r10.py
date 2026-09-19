#!/usr/bin/env python3
"""Generate configs for R8/R9/R10 experiments using dualtower1 (TM-style decoder)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = PROJECT_ROOT / "src" / "train_v1.py"  # 使用 V1 训练脚本


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch R8/R9/R10 experiments with TM-style decoder.")
    parser.add_argument(
        "--exp-tag",
        default=None,
        help="Optional explicit experiment tag. Defaults to exp_tm_decoder_YYYYmmdd_HHMMSS.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="Seeds to run for each variant.",
    )
    parser.add_argument(
        "--launch-screen",
        action="store_true",
        help="Launch the generated runner in a detached screen session.",
    )
    return parser.parse_args()


def set_nested(dct: dict, key: str, value) -> None:
    parts = key.split(".")
    cur = dct
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_variants() -> list[tuple[str, Path, dict]]:
    """R8/R9/R10 variants"""
    base_config = PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_full.yml"

    return [
        # R8: TM-style decoder from context_hidden (单尺度时间投影)
        (
            "R8_tm_decoder_from_context_hidden",
            base_config,
            {
                "model.prediction_mode": "tm_decoder_head",
                "model.tm_decoder_input": "context_hidden",
                "model.use_multiscale": False,
                "model.use_role_embedding": True,
                "model.query_tower_mode": "mlp",
                "model.interaction_mode": "cross_attention",
                "model.head_mode": "linear",
            },
        ),
        # R9: TM-style decoder from multiscale features (多尺度融合)
        (
            "R9_tm_decoder_multiscale",
            base_config,
            {
                "model.prediction_mode": "tm_decoder_head",
                "model.tm_decoder_input": "multiscale",
                "model.use_multiscale": True,
                "model.use_role_embedding": True,
                "model.query_tower_mode": "mlp",
                "model.interaction_mode": "cross_attention",
                "model.head_mode": "linear",
            },
        ),
        # R10: TM-style decoder + query as conditioning (R8成功后的扩展)
        (
            "R10_tm_decoder_with_query_conditioning",
            base_config,
            {
                "model.prediction_mode": "tm_decoder_head",
                "model.tm_decoder_input": "context_hidden",
                "model.use_multiscale": False,
                "model.use_query_conditioning": True,
                "model.use_role_embedding": True,
                "model.query_tower_mode": "mlp",
                "model.interaction_mode": "cross_attention",
                "model.head_mode": "linear",
            },
        ),
    ]


def write_runner(exp_root: Path) -> Path:
    runner = exp_root / "run_r8_r9_r10.sh"
    content = """#!/usr/bin/env bash
set -uo pipefail
EXP_ROOT="${1:?need EXP_ROOT}"

cd /root/Smart-Home-Assistant-qianlong/Two-tower
LOG="$EXP_ROOT/master.log"
STATUS_FILE="$EXP_ROOT/status.json"

echo "[start] $(date)" | tee -a "$LOG"
overall_status=0

tail -n +2 "$EXP_ROOT/runlist.tsv" | while IFS=$'\\t' read -r group seed cfg out_name; do
  OUT_DIR="$EXP_ROOT/$out_name"
  mkdir -p "$OUT_DIR"
  echo "==== [$group seed=$seed] $(date) ====" | tee -a "$LOG"
  python src/train_v1.py --config "$cfg" --output_dir "$OUT_DIR" 2>&1 | tee "$OUT_DIR/train.log"
  cmd_status=${PIPESTATUS[0]}
  echo "$cmd_status" > "$OUT_DIR/exit_status.txt"
  if [ "$cmd_status" -ne 0 ]; then
    overall_status=1
    echo "[error] $group seed=$seed failed with exit code $cmd_status" | tee -a "$LOG"
  else
    echo "[ok] $group seed=$seed completed" | tee -a "$LOG"
  fi
done

if [ "$overall_status" -eq 0 ]; then
  echo '{"status":"completed"}' > "$STATUS_FILE"
else
  echo '{"status":"completed_with_failures"}' > "$STATUS_FILE"
fi

echo "[done] $(date)" | tee -a "$LOG"
"""
    runner.write_text(content, encoding="utf-8")
    runner.chmod(0o755)
    return runner


def main() -> None:
    args = parse_args()
    exp_tag = args.exp_tag or f"exp_tm_decoder_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_root = PROJECT_ROOT / "output" / exp_tag
    if exp_root.exists():
        raise FileExistsError(f"Experiment root already exists: {exp_root}")

    configs_dir = exp_root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=False)

    runlist_path = exp_root / "runlist.tsv"
    metadata_path = exp_root / "launch_metadata.json"

    variants = build_variants()
    with runlist_path.open("w", encoding="utf-8") as runlist:
        runlist.write("group\tseed\tconfig\tout_name\n")
        for name, base_path, overrides in variants:
            base_cfg = load_yaml(base_path)
            for seed in args.seeds:
                cfg = copy.deepcopy(base_cfg)
                cfg.setdefault("control", {})["seed"] = seed

                # 固定实验设置
                single_device = cfg.setdefault("single_device_task", {})
                single_device["target_sensor"] = "LS019"
                single_device["hist_events"] = 32
                single_device["pred_events"] = 4
                single_device["context_max_len"] = 32
                single_device["include_aux_context"] = False

                model = cfg.setdefault("model", {})
                model["context_backbone"] = "timemixer_full"
                model["context_max_len"] = 32
                model["pred_len"] = 4
                model["timemixer_pred_len"] = 4

                for key, value in overrides.items():
                    set_nested(cfg, key, value)

                out_name = f"{name}_seed{seed}"
                cfg.setdefault("checkpoint", {})["dir"] = f"output/{exp_tag}/{out_name}"

                cfg_path = configs_dir / f"{out_name}.yml"
                with cfg_path.open("w", encoding="utf-8") as f:
                    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

                runlist.write(f"{name}\t{seed}\t{cfg_path}\t{out_name}\n")

    runner_path = write_runner(exp_root)

    metadata = {
        "exp_tag": exp_tag,
        "exp_root": str(exp_root),
        "configs_dir": str(configs_dir),
        "runlist": str(runlist_path),
        "runner": str(runner_path),
        "train_script": str(TRAIN_SCRIPT),
        "session_name": f"{exp_tag}_train",
        "variants": [name for name, _, _ in variants],
        "seeds": args.seeds,
        "note": "R8/R9/R10 experiments using dualtower1 with TM-style decoder",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.launch_screen:
        session_name = metadata["session_name"]
        subprocess.run(
            [
                "screen",
                "-dmS",
                session_name,
                "bash",
                "-lc",
                f"{runner_path} {exp_root}",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )

    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
