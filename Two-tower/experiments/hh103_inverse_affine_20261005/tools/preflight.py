"""Read-only data/normalization audit. Never constructs or trains a predictor."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train import create_data_module


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(config):
    cfg = yaml.safe_load(config.read_text())
    baseline = yaml.safe_load((ROOT / "original/base.yml").read_text())
    m = create_data_module(cfg)
    assert m.cfg.normalization_stats_csv == [m.cfg.train_csv, "single_hh103_d30_train.csv"]
    assert cfg["model"]["time_feature_scale_mode"] == "valid_tokens"
    assert cfg["model"]["timemixer_denorm_mode"] == "inverse_affine"
    expected = __import__("copy").deepcopy(baseline)
    expected["model"]["timemixer_denorm_mode"] = "inverse_affine"
    expected["checkpoint"]["dir"] = cfg["checkpoint"]["dir"]
    expected["experiment_note"] = cfg["experiment_note"]
    assert cfg == expected, "Unexpected config change beyond denorm and output metadata"
    base_root = Path("/root/autodl-tmp/hh103_per_device_train_norm_20261003")
    for source in (base_root / "src").rglob("*.py"):
        relative = source.relative_to(base_root)
        if str(relative) != "src/model/timemixer.py":
            assert sha(ROOT / relative) == sha(source), str(relative)
    assert cfg["model"]["query_midlayer_injection"] is True
    assert cfg["model"].get("query_midlayer_bidirectional", False) is False
    assert cfg["model"]["query_tower_mode"] == "timemixer"
    for field in ["optimizer", "scheduler", "train", "loss", "query_config"]:
        assert cfg[field] == baseline[field], f"Unrequested change: {field}"
    for field, value in baseline["model"].items():
        if field not in ["time_feature_scale_mode", "timemixer_denorm_mode"]:
            assert cfg["model"][field] == value, field
    assert cfg["dataset"]["sensor_vocab_names"] == baseline["dataset"]["sensor_vocab_names"]
    for field in ["train_csv", "val_csv", "test_csv", "data_dir"]:
        assert cfg["dataset"][field] == baseline["dataset"][field]
    m._validate_explicit_normalization_config()
    frames = {"train": m._load_csv(m.cfg.train_csv), "val": m._load_csv(m.cfg.val_csv),
              "test": m._load_csv(m.cfg.test_csv), "calibration": m._load_csv("single_hh103_d30_train.csv")}
    source_houses = {"hh101", "hh102", "hh104", "hh105", "hh106"}
    for split in ["train", "val"]:
        assert set(frames[split].house) == source_houses
    for split in ["test", "calibration"]:
        assert set(frames[split].house) == {"hh103"}
    # Every device belongs to its house namespace, including duplicate LS numbers across houses.
    for frame in frames.values():
        assert (frame.d_name.str.split(":").str[0] == frame.house).all()
    assert not (set(frames["train"].d_name) & set(frames["calibration"].d_name))
    for house in source_houses:
        assert pd.to_datetime(frames["train"].loc[frames["train"].house == house, "ts"], format="mixed").max() <= pd.to_datetime(frames["val"].loc[frames["val"].house == house, "ts"], format="mixed").min()
    assert pd.to_datetime(frames["calibration"].ts, format="mixed").max() < pd.to_datetime(frames["test"].ts, format="mixed").min()
    names = m._validate_metadata_vocab(frames["train"], frames["val"], frames["test"])
    refs = pd.concat([frames["train"], frames["calibration"]], ignore_index=True)
    m._validate_explicit_stats(refs, frames["train"], frames["val"], frames["test"])
    m.value_stats_by_sensor = m._compute_value_stats_by_sensor(refs)
    m.value_mean, m.value_std = m._compute_value_stats(frames["train"])
    m.sensor_vocab = m._build_sensor_vocab_from_names(names)
    assert len(m.sensor_vocab) == 119
    assert not m.uses_context_normalization
    with np.load(cfg["model"]["semantic_device_embedding_path"], allow_pickle=False) as emb:
        assert set(names).issubset(set(map(str, emb["sensor_names"].tolist())))
    target_stats = m._compute_value_stats_by_sensor(frames["calibration"])
    assert all(m.value_stats_by_sensor[n] == stats for n, stats in target_stats.items())
    source_stats = m._compute_value_stats_by_sensor(frames["train"])
    assert all(m.value_stats_by_sensor[n] == stats for n, stats in source_stats.items())
    # Construct only the small real target test Dataset, not the source training Dataset.
    ds = m._build_dataset(frames["test"], split="test")
    assert len(ds) == 2311
    max_error, queries = 0.0, 0
    for i in range(len(ds)):
        sample = ds[i]
        assert "query_norm_mean" not in sample
        valid = sample["mask_reg"].bool()
        ids = sample["query_sensor"][valid].numpy()
        normalized = sample["target_reg"][valid, 0].numpy()
        restored = m.inverse_transform_values(normalized, ids)
        raw = ds.raw_values[ds._build_queries(int(ds.anchor_indices[i])), 0]
        assert len(raw) == len(restored)
        max_error = max(max_error, float(np.max(np.abs(raw - restored))))
        queries += len(raw)
    assert queries == 62583 and max_error < 1e-4
    files = {
        "source_train": Path(m.cfg.data_dir) / m.cfg.train_csv,
        "source_val": Path(m.cfg.data_dir) / m.cfg.val_csv,
        "target_train_calibration": Path(m.cfg.data_dir) / "single_hh103_d30_train.csv",
        "target_test": Path(m.cfg.data_dir) / m.cfg.test_csv,
        "semantic_embeddings": Path(cfg["model"]["semantic_device_embedding_path"]),
        "config": config,
        "data_module": ROOT / "src/casas/data_module.py",
        "train_entrypoint": ROOT / "src/train.py",
        "timemixer_inverse_affine": ROOT / "src/model/timemixer.py",
        "dual_tower_unchanged": ROOT / "src/casas/dual_tower_model.py",
    }
    return {
        "status": "prepared_not_trained", "protocol": "LOO with target-train-history per-device calibration",
        "model": "E3a semantic", "time_encoding": "valid_tokens", "internal_denorm": "inverse_affine", "affine_divisor_floor": 1e-5,
        "target_house": "hh103", "source_houses": sorted(source_houses),
        "metadata_vocabulary_size": len(names), "devices_with_train_stats": len(m.value_stats_by_sensor),
        "source_global_fallback": {"mean": m.value_mean, "std": m.value_std},
        "rows": {split: len(frame) for split, frame in frames.items()},
        "test_windows": len(ds), "test_query_rows": queries,
        "test_label_roundtrip_max_abs_error": max_error,
        "per_device_stats": {n: {"mean": v[0], "std": v[1]} for n, v in sorted(m.value_stats_by_sensor.items())},
        "files": {name: {"path": str(p), "sha256": sha(p)} for name, p in files.items()},
        "checks": ["source-only optimization and validation splits", "target calibration precedes test",
                   "each active device has its own train statistics", "same 119 metadata vocabulary entries",
                   "same task, E3a and optimizer settings", "full target Dataset label roundtrip",
                   "no model forward or training in this preflight"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/loo_hh103_inverse_affine.yml")
    parser.add_argument("--output", type=Path, default=ROOT / "checks/preflight.json")
    args = parser.parse_args()
    result = run(args.config.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ["per_device_stats", "files"]}, ensure_ascii=False, indent=2))
