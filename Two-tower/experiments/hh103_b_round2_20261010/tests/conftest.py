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

