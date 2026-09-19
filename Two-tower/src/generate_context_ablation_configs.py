"""Generate context ablation (A/B/C) configs from the LR-pilot winner.

A. full multi-type context (pilot winner is reused directly when available).
B. discrete devices (M/MA/D/L) capped at a smaller per-device budget.
C. context restricted to query devices only; anchors keep the full M2M pool
   so all three arms score exactly the same anchor set.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path("/root/Smart-Home-Assistant-pushu/Two-tower")
DISCRETE_PREFIXES = ("MA", "M", "D", "L")
CONTINUOUS_PREFIXES = ("LS", "T")


def is_discrete(device: str) -> bool:
    name = device.upper()
    if name.startswith("LS"):
        return False
    if name.startswith("T"):
        return False
    return name.startswith(DISCRETE_PREFIXES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True,
                        help="Pilot winner config; protocol fields are copied as-is.")
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--discrete-cap", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = yaml.safe_load(args.base_config.read_text(encoding="utf-8"))
    out_dir = args.out_dir
    (out_dir / "configs").mkdir(parents=True, exist_ok=True)

    context_devices = list(base["query_config"]["context_sensors"])
    query_devices = list(base["query_config"]["query_sensors"])
    discrete = sorted(d for d in context_devices if is_discrete(d))
    if not discrete:
        raise ValueError("No discrete context devices found; ablation is meaningless.")

    arms = {}

    cfg_a = copy.deepcopy(base)
    cfg_a["experiment_note"] = (
        "Context ablation arm A: full multi-type context, per-device cap "
        f"{cfg_a['query_config']['context_per_device_cap']}. lr={args.lr}."
    )
    arms["A_full_context"] = cfg_a

    cfg_b = copy.deepcopy(base)
    cfg_b["query_config"]["context_per_device_cap_overrides"] = {
        d: args.discrete_cap for d in discrete
    }
    cfg_b["experiment_note"] = (
        f"Context ablation arm B: discrete devices (M/MA/D/L) capped at "
        f"{args.discrete_cap} events each; LS/T keep the default cap. lr={args.lr}."
    )
    arms["B_discrete_cap"] = cfg_b

    cfg_c = copy.deepcopy(base)
    cfg_c["query_config"]["context_sensors"] = list(query_devices)
    # Keep anchor eligibility on the full pool so A/B/C share identical anchors.
    cfg_c["query_config"]["anchor_context_sensors"] = list(context_devices)
    cfg_c["experiment_note"] = (
        "Context ablation arm C: context restricted to query (LS/T) devices; "
        f"anchors still use the full M2M pool. lr={args.lr}."
    )
    arms["C_query_only_context"] = cfg_c

    manifest = {"lr": args.lr, "discrete_cap": args.discrete_cap, "arms": {}}
    for name, cfg in arms.items():
        cfg["optimizer"]["lr"] = args.lr
        cfg["checkpoint"]["dir"] = str(out_dir / f"runs/{name}")
        cfg["control"]["subset"] = f"hh105-multitype-v2-ctx-ablation-{name}"
        path = out_dir / "configs" / f"{name}.yml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
        manifest["arms"][name] = str(path)
        print("wrote", path)

    (out_dir / "ablation_manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
