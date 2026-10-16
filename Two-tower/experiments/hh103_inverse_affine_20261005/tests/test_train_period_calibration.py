"""Behavioral checks for target-history calibration without target training examples."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from casas.data_module import CasasDataConfig, CasasDataModule
from casas.dataset import QueryConfig
from train import create_data_module, create_model


def frame(house, day, shift=0):
    rows = []
    for i in range(12):
        for j, name in enumerate(["A", "B"]):
            rows.append({
                "ts": (pd.Timestamp(day) + pd.Timedelta(minutes=2*i+j)).isoformat(),
                "house": house, "d_name": f"{house}:{name}",
                "d_value": shift + (10 if j == 0 else 100) + (-2 if i % 2 == 0 else 2),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def data(tmp_path):
    for name, df in {
        "source_train.csv": frame("source", "2024-01-01"),
        "source_val.csv": frame("source", "2024-01-02", 11),
        "target_train.csv": frame("target", "2024-01-01", 1000),
        "target_test.csv": frame("target", "2024-01-03", 1011),
    }.items():
        df.to_csv(tmp_path / name, index=False)
    return CasasDataConfig(
        data_dir=str(tmp_path), batch_size=2, num_workers=0, pin_memory=False,
        train_csv="source_train.csv", val_csv="source_val.csv", test_csv="target_test.csv",
        normalize_values=True, value_normalization="per_device",
        normalization_stats_csv=["source_train.csv", "target_train.csv"],
        sensor_vocab_names=["source:A", "source:B", "target:A", "target:B", "unused"],
        pad_context_to_max=True,
    )


def module(cfg):
    m = CasasDataModule(cfg, QueryConfig(
        history_window_sec=180, query_span_sec=180, context_max_len=8,
        query_max_len=8, query_mode="first", group_key="house",
    ))
    m.setup()
    return m


def test_own_device_train_stats_and_no_calibration_rows_in_train(data):
    m = module(data)
    assert not m.uses_context_normalization
    assert m.value_stats_by_sensor["source:A"] == pytest.approx((10, 2))
    assert m.value_stats_by_sensor["target:A"] == pytest.approx((1010, 2))
    assert m.value_stats_by_sensor["target:B"] == pytest.approx((1100, 2))
    assert len(m.sensor_vocab) == 5  # Preserve metadata-only devices and IDs.
    assert set(m.train_dataset.group_vocab) == {"source"}
    assert set(m.val_dataset.group_vocab) == {"source"}
    assert set(m.test_dataset.group_vocab) == {"target"}
    assert len(m.train_dataset.raw_values) == 24  # Never concatenated target calibration rows.
    for ds in [m.train_dataset, m.val_dataset, m.test_dataset]:
        expected = []
        names = {i: n for n, i in m.sensor_vocab.items()}
        for raw, idx in zip(ds.raw_values[:, 0], ds.sensor_indices):
            mean, std = m.value_stats_by_sensor[names[int(idx)]]
            expected.append((raw - mean) / std)
        np.testing.assert_allclose(ds.values[:, 0], expected)
        np.testing.assert_allclose(
            m.inverse_transform_values(ds.values[:, 0], ds.sensor_indices),
            ds.raw_values[:, 0], atol=1e-4,
        )
    batch = next(iter(m.test_dataloader()))
    assert "query_norm_mean" not in batch
    valid = batch["mask_reg"].bool()
    restored = m.inverse_transform_values(
        batch["target_reg"].squeeze(-1)[valid].numpy(), batch["query_sensor"][valid].numpy()
    )
    assert np.isfinite(restored).all()


def test_changing_target_calibration_cannot_change_source_samples(data):
    a = module(data)
    path = Path(data.data_dir) / "target_train.csv"
    df = pd.read_csv(path); df["d_value"] += 50000; df.to_csv(path, index=False)
    b = module(data)
    assert a.sensor_vocab == b.sensor_vocab
    assert a.value_mean == b.value_mean and a.value_std == b.value_std
    for split in ["train_dataset", "val_dataset"]:
        np.testing.assert_array_equal(getattr(a, split).values, getattr(b, split).values)
    assert b.value_stats_by_sensor["target:A"][0] == pytest.approx(51010)


def test_val_test_readings_do_not_change_any_normalization_stats(data):
    a = module(data)
    for filename in ["source_val.csv", "target_test.csv"]:
        path = Path(data.data_dir) / filename
        df = pd.read_csv(path); df["d_value"] = df["d_value"] * 1000 + 9876
        df.to_csv(path, index=False)
    b = module(data)
    assert a.value_stats_by_sensor == b.value_stats_by_sensor
    assert a.value_mean == b.value_mean and a.value_std == b.value_std


def test_target_without_own_context_still_uses_fixed_training_stats(data):
    path = Path(data.data_dir) / "target_test.csv"
    df = pd.read_csv(path)
    df.loc[:6, "d_name"] = "target:A"
    df.to_csv(path, index=False)
    m = module(data); ds = m.test_dataset
    i = list(ds.anchor_indices).index(6)
    sample = ds[i]
    target_b = m.sensor_vocab["target:B"]
    assert target_b not in sample["context_sensor"].tolist()
    positions = sample["query_sensor"] == target_b
    assert positions.any()
    raw = m.inverse_transform_values(
        sample["target_reg"][positions, 0].numpy(), sample["query_sensor"][positions].numpy()
    )
    np.testing.assert_allclose(raw, df.iloc[[7, 9]]["d_value"].to_numpy(), atol=1e-4)


@pytest.mark.parametrize("changes,match", [
    ({"strict_source_stats": True}, "strict_source_stats"),
    ({"vocab_stats_csv": "target_train.csv"}, "vocab_stats_csv"),
    ({"value_normalization": "context"}, "per_device"),
    ({"normalize_values": False}, "per_device"),
    ({"normalization_stats_csv": ["source_train.csv", "target_test.csv"]}, "val/test"),
    ({"normalization_stats_csv": ["source_train.csv", "source_train.csv"]}, "duplicate"),
    ({"normalization_stats_csv": ["target_train.csv"]}, "source train_csv"),
    ({"sensor_vocab_names": []}, "sensor_vocab_names"),
])
def test_invalid_calibration_protocol_fails_loudly(data, changes, match):
    with pytest.raises(ValueError, match=match):
        module(replace(data, **changes))


def test_missing_device_stats_fail_instead_of_global_fallback(data):
    with pytest.raises(ValueError, match="Missing per-device training statistics"):
        module(replace(data, normalization_stats_csv=["source_train.csv"]))


def test_nonfinite_calibration_readings_fail(data):
    path = Path(data.data_dir) / "target_train.csv"
    df = pd.read_csv(path); df.loc[0, "d_value"] = float("nan"); df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="non-finite"):
        module(data)


def test_yaml_to_training_entrypoint_and_small_cpu_forward(data):
    cfg = yaml.safe_load((ROOT / "configs/loo_hh103_per_device_train.yml").read_text())
    cfg = deepcopy(cfg)
    cfg["dataset"].update(vars(data))
    cfg["query_config"].update(
        history_window_sec=180, query_span_sec=180, context_max_len=16, query_max_len=8,
        context_sensors=None, query_sensors=None,
    )
    m = create_data_module(cfg); m.setup()
    assert m.cfg.normalization_stats_csv == data.normalization_stats_csv
    cfg["model"].update(
        context_max_len=16, pred_len=8, timemixer_pred_len=8,
        d_model=8, query_mlp_hidden=8, moving_avg=3,
        num_sensors=len(m.sensor_vocab), device_embedding_mode="learned",
        timemixer_share_device_embedding=True,
    )
    g = create_model(cfg, torch.device("cpu")); g.eval()
    assert g.time_encoder.scale_mode == "valid_tokens"
    assert all(n.denorm_mode == "legacy" for n in g.context_tower.timemixer_backbone.timemixer.normalize_layers)
    with torch.inference_mode():
        batch = next(iter(m.test_dataloader()))
        out = g(batch)["prediction"]
    assert out.shape == batch["target_reg"].shape
    assert torch.isfinite(out[batch["mask_reg"].bool()]).all()
