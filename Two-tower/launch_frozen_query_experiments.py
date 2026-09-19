#!/usr/bin/env python3
"""Generate and launch frozen-context/query-tower experiments."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from datetime import datetime
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
BASE_CONFIG = PROJECT_ROOT / "config_dt_ls019_32_noaux_tmctx_full.yml"
TRAIN_SCRIPT = PROJECT_ROOT / "src" / "train_v2.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch frozen context and query tower experiments.")
    parser.add_argument("--exp-tag", default=None)
    parser.add_argument("--b0-ckpt", required=True, help="B0 TimeMixer checkpoint to load into context tower.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--scheduler-name", default="none")
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=["exp1", "exp2", "exp3", "all"],
        default=["all"],
        help="Experiment groups to generate.",
    )
    parser.add_argument("--launch-screen", action="store_true")
    return parser.parse_args()


def set_nested(dct: dict, key: str, value) -> None:
    cur = dct
    parts = key.split(".")
    for part in parts[:-1]:
        cur = cur.setdefault(part, {})
    cur[parts[-1]] = value


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_variants(groups: set[str], b0_ckpt: str) -> list[tuple[str, dict]]:
    common = {
        "control.model_name": "dual_tower_v2_frozen_query",
        "single_device_task.target_sensor": "LS019",
        "single_device_task.hist_events": 32,
        "single_device_task.pred_events": 4,
        "single_device_task.context_max_len": 32,
        "single_device_task.include_aux_context": False,
        "model.context_backbone": "timemixer_full",
        "model.context_max_len": 32,
        "model.pred_len": 4,
        "model.timemixer_pred_len": 4,
        "model.context_pretrained_ckpt": b0_ckpt,
        "model.freeze_context": True,
        "model.use_role_embedding": True,
        "model.query_input_mode": "explicit_future",
        "model.tm_decoder_input": "multiscale",
        "model.use_multiscale": True,
    }

    variants: list[tuple[str, dict]] = []
    if "all" in groups or "exp1" in groups:
        variants.extend(
            [
                (
                    "F1_frozen_ctx_tmcond_mlp_query",
                    {
                        **common,
                        "model.prediction_mode": "tm_decoder_head",
                        "model.use_query_conditioning": True,
                        "model.query_backbone": "mlp",
                        "model.query_tower_mode": "mlp",
                        "model.interaction_mode": "cross_attention",
                        "model.head_mode": "linear",
                    },
                ),
                (
                    "F1_frozen_ctx_crossattn_mlp_query",
                    {
                        **common,
                        "model.prediction_mode": "interaction_head",
                        "model.use_query_conditioning": False,
                        "model.query_backbone": "mlp",
                        "model.query_tower_mode": "mlp",
                        "model.interaction_mode": "cross_attention",
                        "model.head_mode": "mlp",
                    },
                ),
            ]
        )
    if "all" in groups or "exp2" in groups:
        variants.extend(
            [
                (
                    "F2_frozen_ctx_tmcond_querytm",
                    {
                        **common,
                        "model.prediction_mode": "tm_decoder_head",
                        "model.use_query_conditioning": True,
                        "model.query_backbone": "timemixer",
                        "model.query_tower_mode": "mlp",
                        "model.interaction_mode": "cross_attention",
                        "model.head_mode": "linear",
                    },
                ),
                (
                    "F2_frozen_ctx_crossattn_querytm",
                    {
                        **common,
                        "model.prediction_mode": "interaction_head",
                        "model.use_query_conditioning": False,
                        "model.query_backbone": "timemixer",
                        "model.query_tower_mode": "mlp",
                        "model.interaction_mode": "cross_attention",
                        "model.head_mode": "mlp",
                    },
                ),
            ]
        )
    if "all" in groups or "exp3" in groups:
        for interaction in ["cross_attention", "context_broadcast", "dot_product"]:
            variants.append(
                (
                    f"F3_frozen_ctx_querytm_{interaction}",
                    {
                        **common,
                        "model.prediction_mode": "interaction_head",
                        "model.use_query_conditioning": False,
                        "model.query_backbone": "timemixer",
                        "model.query_tower_mode": "mlp",
                        "model.interaction_mode": interaction,
                        "model.head_mode": "mlp",
                    },
                )
            )
    return variants


def write_runner(exp_root: Path) -> Path:
    runner = exp_root / "run_frozen_query.sh"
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
    exp_tag = args.exp_tag or f"exp_frozen_query_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_root = PROJECT_ROOT / "output" / exp_tag
    if exp_root.exists():
        raise FileExistsError(f"Experiment root already exists: {exp_root}")
    configs_dir = exp_root / "configs"
    configs_dir.mkdir(parents=True, exist_ok=False)

    base_cfg = load_yaml(BASE_CONFIG)
    groups = set(args.groups)
    variants = build_variants(groups, str(Path(args.b0_ckpt).resolve()))
    runlist_path = exp_root / "runlist.tsv"
    with runlist_path.open("w", encoding="utf-8") as runlist:
        runlist.write("group\tseed\tconfig\tout_name\n")
        for name, overrides in variants:
            for seed in args.seeds:
                cfg = copy.deepcopy(base_cfg)
                set_nested(cfg, "control.seed", seed)
                set_nested(cfg, "optimizer.lr", float(args.lr))
                set_nested(cfg, "train.epochs", int(args.epochs))
                set_nested(cfg, "train.patience", int(args.patience))
                set_nested(cfg, "scheduler.name", args.scheduler_name)
                set_nested(cfg, "scheduler.warmup_epochs", int(args.warmup_epochs))
                cfg.setdefault("scheduler", {}).setdefault("warmup_start_factor", 0.1)
                for key, value in overrides.items():
                    set_nested(cfg, key, value)

                out_name = f"{name}_seed{seed}"
                set_nested(cfg, "checkpoint.dir", f"output/{exp_tag}/{out_name}")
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
        "b0_ckpt": str(Path(args.b0_ckpt).resolve()),
        "variants": [name for name, _ in variants],
        "seeds": args.seeds,
        "lr": args.lr,
        "scheduler_name": args.scheduler_name,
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
