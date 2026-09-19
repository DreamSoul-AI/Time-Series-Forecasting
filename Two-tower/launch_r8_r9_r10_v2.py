#!/usr/bin/env python3
"""为 R8/R9/R10 生成新的 V2 配置，并使用 train_v2.py 启动实验。"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from datetime import datetime
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
TRAIN_SCRIPT = PROJECT_ROOT / "src" / "train_v2.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch R8/R9/R10 experiments with dualtower2.")
    parser.add_argument(
        "--exp-tag",
        default=None,
        help="Optional experiment tag. Default: exp_tm_decoder_v2_YYYYmmdd_HHMMSS",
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
        help="Launch generated runner in a detached screen session.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["R8", "R9", "R10"],
        default=None,
        help="Optional subset to launch, e.g. --variants R9 for convergence sweep.",
    )
    parser.add_argument(
        "--lr-sweep",
        nargs="+",
        type=float,
        default=None,
        help="Optional optimizer.lr values. Each value creates one run per variant/seed.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override train.epochs for generated configs.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Override train.patience for generated configs.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=None,
        help="Set scheduler.warmup_epochs for generated configs.",
    )
    parser.add_argument(
        "--scheduler-name",
        default=None,
        help="Override scheduler.name, e.g. none or StepLR.",
    )
    parser.add_argument(
        "--scheduler-step-size",
        type=int,
        default=None,
        help="Override scheduler.step_size for generated configs.",
    )
    parser.add_argument(
        "--scheduler-gamma",
        type=float,
        default=None,
        help="Override scheduler.gamma for generated configs.",
    )
    parser.add_argument(
        "--tm-decoder-denorm",
        action="store_true",
        help="Apply TimeMixer normalize_layers[0] denorm after TM-style decoder head.",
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
    base_config = PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_full.yml"
    common = {
        "control.model_name": "dual_tower_v2",
        "model.context_backbone": "timemixer_full",
        "model.context_max_len": 32,
        "model.pred_len": 4,
        "model.timemixer_pred_len": 4,
        "model.prediction_mode": "tm_decoder_head",
        "model.use_role_embedding": True,
        "model.query_tower_mode": "mlp",
        "model.query_input_mode": "explicit_future",
        "model.interaction_mode": "cross_attention",
        "model.head_mode": "linear",
    }

    return [
        (
            "R8_tm_decoder_from_context_hidden_v2",
            base_config,
            {
                **common,
                "model.tm_decoder_input": "context_hidden",
                "model.use_multiscale": False,
                "model.use_query_conditioning": False,
            },
        ),
        (
            "R9_tm_decoder_multiscale_native_v2",
            base_config,
            {
                **common,
                "model.tm_decoder_input": "multiscale",
                "model.use_multiscale": True,
                "model.use_query_conditioning": False,
            },
        ),
        (
            "R10_tm_decoder_query_conditioning_v2",
            base_config,
            {
                **common,
                "model.tm_decoder_input": "context_hidden",
                "model.use_multiscale": False,
                "model.use_query_conditioning": True,
                "model.tm_condition_strength": 0.1,
            },
        ),
    ]


def lr_tag(lr: float) -> str:
    return f"lr{lr:.0e}".replace("+", "").replace("-", "m")


def write_runner(exp_root: Path) -> Path:
    runner = exp_root / "run_r8_r9_r10_v2.sh"
    content = """#!/usr/bin/env bash
set -uo pipefail
EXP_ROOT="${1:?need EXP_ROOT}"

cd /root/Smart-Home-Assistant-qianlong/Two-tower
LOG="$EXP_ROOT/master.log"
STATUS_FILE="$EXP_ROOT/status.json"

echo "[start] $(date)" | tee -a "$LOG"
overall_status=0
completed=0
failed=0

{
  read -r _
  while IFS=$'\\t' read -r group seed cfg out_name; do
    OUT_DIR="$EXP_ROOT/$out_name"
    mkdir -p "$OUT_DIR"
    echo "==== [$group seed=$seed] $(date) ====" | tee -a "$LOG"
    python src/train_v2.py --config "$cfg" --output_dir "$OUT_DIR" 2>&1 | tee "$OUT_DIR/train.log"
    cmd_status=${PIPESTATUS[0]}
    echo "$cmd_status" > "$OUT_DIR/exit_status.txt"
    if [ "$cmd_status" -ne 0 ]; then
      overall_status=1
      failed=$((failed + 1))
      echo "[error] $group seed=$seed failed with exit code $cmd_status" | tee -a "$LOG"
    else
      completed=$((completed + 1))
      echo "[ok] $group seed=$seed completed" | tee -a "$LOG"
    fi
  done
} < "$EXP_ROOT/runlist.tsv"

python - <<'PY' "$STATUS_FILE" "$completed" "$failed" "$overall_status"
import json
import sys
path, completed, failed, overall_status = sys.argv[1:]
payload = {
    "status": "completed" if overall_status == "0" else "completed_with_failures",
    "completed": int(completed),
    "failed": int(failed),
}
with open(path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2, ensure_ascii=False)
PY

echo "[done] $(date)" | tee -a "$LOG"
"""
    runner.write_text(content, encoding="utf-8")
    runner.chmod(0o755)
    return runner


def main() -> None:
    args = parse_args()
    exp_tag = args.exp_tag or f"exp_tm_decoder_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_root = PROJECT_ROOT / "output" / exp_tag
    if exp_root.exists():
        raise FileExistsError(f"Experiment root already exists: {exp_root}")

    configs_dir = exp_root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=False)

    variants = build_variants()
    if args.variants:
        requested = set(args.variants)
        variants = [variant for variant in variants if variant[0].split("_", 1)[0] in requested]
        if not variants:
            raise ValueError(f"No variants selected from {args.variants}")

    lr_values = args.lr_sweep or [None]
    runlist_path = exp_root / "runlist.tsv"
    with runlist_path.open("w", encoding="utf-8") as runlist:
        runlist.write("group\tseed\tconfig\tout_name\n")
        for name, base_path, overrides in variants:
            base_cfg = load_yaml(base_path)
            for lr in lr_values:
                for seed in args.seeds:
                    cfg = copy.deepcopy(base_cfg)
                    cfg.setdefault("control", {})["seed"] = seed

                    single_device = cfg.setdefault("single_device_task", {})
                    single_device["target_sensor"] = "LS019"
                    single_device["hist_events"] = 32
                    single_device["pred_events"] = 4
                    single_device["context_max_len"] = 32
                    single_device["include_aux_context"] = False

                    for key, value in overrides.items():
                        set_nested(cfg, key, value)

                    if lr is not None:
                        set_nested(cfg, "optimizer.lr", float(lr))
                    if args.epochs is not None:
                        set_nested(cfg, "train.epochs", int(args.epochs))
                    if args.patience is not None:
                        set_nested(cfg, "train.patience", int(args.patience))
                    if args.warmup_epochs is not None:
                        set_nested(cfg, "scheduler.warmup_epochs", int(args.warmup_epochs))
                        cfg.setdefault("scheduler", {}).setdefault("warmup_start_factor", 0.1)
                    if args.scheduler_name is not None:
                        set_nested(cfg, "scheduler.name", args.scheduler_name)
                    if args.scheduler_step_size is not None:
                        set_nested(cfg, "scheduler.step_size", int(args.scheduler_step_size))
                    if args.scheduler_gamma is not None:
                        set_nested(cfg, "scheduler.gamma", float(args.scheduler_gamma))
                    if args.tm_decoder_denorm:
                        set_nested(cfg, "model.tm_decoder_denorm", True)

                    lr_suffix = f"_{lr_tag(lr)}" if lr is not None else ""
                    out_name = f"{name}{lr_suffix}_seed{seed}"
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
        "lr_sweep": args.lr_sweep,
        "epochs_override": args.epochs,
        "patience_override": args.patience,
        "warmup_epochs": args.warmup_epochs,
        "scheduler_name": args.scheduler_name,
        "scheduler_step_size": args.scheduler_step_size,
        "scheduler_gamma": args.scheduler_gamma,
        "tm_decoder_denorm": args.tm_decoder_denorm,
        "note": "R8/R9/R10 experiments using dualtower2 and train_v2",
    }
    (exp_root / "launch_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if args.launch_screen:
        subprocess.run(
            [
                "screen",
                "-dmS",
                metadata["session_name"],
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
