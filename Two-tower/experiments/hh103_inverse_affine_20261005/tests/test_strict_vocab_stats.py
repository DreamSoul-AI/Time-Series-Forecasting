"""Strict source statistics and metadata-only sensor vocabulary tests."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casas.data_module import CasasDataConfig, CasasDataModule


DATA_TMP_ROOT = Path("/root/autodl-tmp/smart_home_nightly_20260923/tmp")


@pytest.fixture
def csv_dir():
    DATA_TMP_ROOT.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="strict-vocab-", dir=DATA_TMP_ROOT))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _events(target_values, aux_name, aux_values):
    rows = []
    for i, (target_value, aux_value) in enumerate(zip(target_values, aux_values)):
        minute = i * 2
        rows.append(
            {
                "ts": f"2024-01-01 00:{minute:02d}:00",
                "d_name": "target",
                "d_value": target_value,
            }
        )
        rows.append(
            {
                "ts": f"2024-01-01 00:{minute + 1:02d}:00",
                "d_name": aux_name,
                "d_value": aux_value,
            }
        )
    return pd.DataFrame(rows)


def _write(path: Path, frame: pd.DataFrame):
    frame.to_csv(path, index=False)


def _strict_config(
    data_dir: Path,
    *,
    metadata_names,
    val_target_values=(100.0, 101.0, 102.0, 103.0),
    **overrides,
):
    data_dir.mkdir(parents=True, exist_ok=True)
    train = _events((1.0, 2.0, 3.0, 4.0), "source", (10.0, 20.0, 30.0, 40.0))
    val = _events(val_target_values, "heldout", (1000.0, 1001.0, 1002.0, 1003.0))
    test = _events((200.0, 201.0, 202.0, 203.0), "heldout", (2000.0, 2001.0, 2002.0, 2003.0))
    _write(data_dir / "train.csv", train)
    _write(data_dir / "val.csv", val)
    _write(data_dir / "test.csv", test)

    metadata_names = overrides.pop("sensor_vocab_names", metadata_names)
    dataset_kwargs = {
        "target_sensor": "target",
        "hist_events": 2,
        "pred_events": 1,
        "context_max_len": 4,
        "include_aux_context": True,
        "aux_sensor_names": ("source", "heldout"),
    }
    dataset_kwargs.update(overrides.pop("dataset_kwargs", {}))
    return CasasDataConfig(
        data_dir=str(data_dir),
        train_csv="train.csv",
        val_csv="val.csv",
        test_csv="test.csv",
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        dataset_mode="single_device_forecast",
        dataset_kwargs=dataset_kwargs,
        normalize_values=True,
        value_normalization=overrides.pop("value_normalization", "global"),
        sensor_vocab_names=list(metadata_names),
        strict_source_stats=overrides.pop("strict_source_stats", True),
        **overrides,
    )


def test_strict_stats_use_train_only_and_metadata_vocab_covers_heldout(csv_dir):
    first = CasasDataModule(
        _strict_config(
            csv_dir / "first",
            metadata_names=["target", "source", "heldout"],
        ),
        query_cfg=None,
    )
    first.setup()

    second_dir = csv_dir / "second"
    second = CasasDataModule(
        _strict_config(
            second_dir,
            metadata_names=["heldout", "target", "source", "unused_metadata_device"],
            val_target_values=(9000.0, 9001.0, 9002.0, 9003.0),
        ),
        query_cfg=None,
    )
    second.setup()

    assert second.value_mean == pytest.approx(first.value_mean)
    assert second.value_std == pytest.approx(first.value_std)
    assert second.value_mean == pytest.approx(np.mean([1, 2, 3, 4, 10, 20, 30, 40]))
    assert second.sensor_vocab["heldout"] in set(second.sensor_vocab.values())
    assert second.sensor_vocab["heldout"] == 0
    assert second.sensor_vocab["source"] == 1
    assert second.sensor_vocab["target"] == 2

    # The held-out split has a real metadata id; it is never mapped to an UNK/padding id.
    heldout_id = second.sensor_vocab["heldout"]
    assert heldout_id in set(second.val_dataset.sensor_indices.tolist())
    sample = second.val_dataset[0]
    valid_ids = set(second.sensor_vocab.values())
    assert set(sample["context_sensor"].tolist()).issubset(valid_ids)
    assert set(sample["query_sensor"].tolist()).issubset(valid_ids)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"vocab_stats_csv": "legacy.csv"}, "vocab_stats_csv"),
        ({"value_normalization": "per_device"}, "global"),
        ({"sensor_vocab_names": []}, "sensor_vocab_names"),
        ({"sensor_vocab_names": ["target", "source", "source", "heldout"]}, "duplicate"),
    ],
)
def test_strict_mode_rejects_legacy_stats_non_global_or_bad_metadata(
    csv_dir, extra, message
):
    config = _strict_config(
        csv_dir,
        metadata_names=["target", "source", "heldout"],
        **extra,
    )
    with pytest.raises(ValueError, match=message):
        CasasDataModule(config, query_cfg=None).setup()


def test_default_config_keeps_legacy_vocab_stats_behavior(csv_dir):
    train = _events((1.0, 2.0, 3.0, 4.0), "source", (10.0, 20.0, 30.0, 40.0))
    val = _events((5.0, 6.0, 7.0, 8.0), "source", (50.0, 60.0, 70.0, 80.0))
    test = _events((9.0, 10.0, 11.0, 12.0), "source", (90.0, 100.0, 110.0, 120.0))
    legacy = _events((100.0, 200.0, 300.0, 400.0), "source", (500.0, 600.0, 700.0, 800.0))
    _write(csv_dir / "train.csv", train)
    _write(csv_dir / "val.csv", val)
    _write(csv_dir / "test.csv", test)
    _write(csv_dir / "legacy.csv", legacy)

    config = CasasDataConfig(
        data_dir=str(csv_dir),
        train_csv="train.csv",
        val_csv="val.csv",
        test_csv="test.csv",
        vocab_stats_csv="legacy.csv",
        batch_size=2,
        num_workers=0,
        pin_memory=False,
        dataset_mode="single_device_forecast",
        dataset_kwargs={
            "target_sensor": "target",
            "hist_events": 2,
            "pred_events": 1,
            "context_max_len": 4,
            "include_aux_context": True,
            "aux_sensor_names": ("source",),
        },
        normalize_values=True,
    )
    module = CasasDataModule(config, query_cfg=None)
    module.setup()

    assert config.strict_source_stats is False
    assert config.sensor_vocab_names is None
    assert module.value_mean == pytest.approx(np.mean([100, 200, 300, 400, 500, 600, 700, 800]))
    assert module.sensor_vocab == {"source": 0, "target": 1}
    assert len(module.train_dataset) == 2
