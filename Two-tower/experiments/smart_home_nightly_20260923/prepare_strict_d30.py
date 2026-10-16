#!/usr/bin/env python3
"""Prepare a preregistered hh103 strict d30 pilot; training starts separately."""
from pathlib import Path
import copy
import json
import numpy as np
import yaml

root = Path("/root/autodl-tmp/smart_home_nightly_20260923")
code = root / "code"
source = code / "configs" / "paper_multihouse_d30"
out = root / "strict_d30" / "configs"
out.mkdir(parents=True, exist_ok=True)
meta = code / "metadata" / "device_semantics" / "multi_hh101_106_minilm_l6_v2.npz"
with np.load(meta) as asset:
    names = [str(name) for name in asset["sensor_names"].tolist()]
assert len(names) == len(set(names)) and all(name.startswith(tuple(f"hh{i}:" for i in range(101,107))) for name in names)
cases = {
    "single_hh103": ("single_hh103.yml", "single_hh103_d30_train.csv", "single_hh103_d30_val.csv"),
    "joint_all6_hh103": ("joint_all6.yml", "multi_all6_d30_train.csv", "multi_all6_d30_val.csv"),
    "loo_hh103_semantic": ("loo_hh103_semantic.yml", "multi_loo_hh103_d30_train.csv", "multi_loo_hh103_d30_val.csv"),
}
manifest = {"target_house": "hh103", "days": 30, "seed": 2, "metadata_vocab": str(meta), "metadata_sensor_count": len(names), "cases": {}}
for case, (template, train_csv, val_csv) in cases.items():
    cfg = copy.deepcopy(yaml.safe_load((source / template).read_text(encoding="utf-8")))
    data = cfg["dataset"]
    data["train_csv"] = train_csv
    data["val_csv"] = val_csv
    data["test_csv"] = "single_hh103_d30_test.csv"
    data["vocab_stats_csv"] = None
    data["sensor_vocab_names"] = names
    data["strict_source_stats"] = True
    data["value_normalization"] = "global"
    cfg["checkpoint"]["dir"] = str(root / "strict_d30" / "output" / case)
    cfg["control"]["subset"] = f"strict-d30-{case}"
    cfg["experiment_note"] = f"Strict d30 hh103 pilot; checkpoint uses {val_csv}; metadata-only vocab; source-train global normalization; test is hh103."
    path = out / f"{case}.yml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    manifest["cases"][case] = {"config": str(path), "train_csv": train_csv, "val_csv": val_csv, "test_csv": data["test_csv"], "output": str(root / "strict_d30" / "output" / case)}
(root / "strict_d30" / "protocol_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=False, indent=2))
