import os
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "Two-tower" / "src"
if str(SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(SRC_DIR))

from casas.dataset import CasasDataset, QueryConfig


def _make_events():
    rows = []
    base = pd.Timestamp("2024-01-01 00:00:00")
    # 0..2400s: M001 every 10s, LS001 every 60s, so anchors near the middle
    # have both a full history window and future LS001 events to query.
    for i in range(240):
        rows.append((base + pd.Timedelta(seconds=10 * i), "M001", float(i % 2)))
    for i in range(40):
        rows.append((base + pd.Timedelta(seconds=60 * i), "LS001", float(i)))
    frame = pd.DataFrame(rows, columns=["ts", "d_name", "d_value"])
    return frame.sort_values("ts").reset_index(drop=True)


def _context_counts(cfg: QueryConfig) -> dict[str, int]:
    dataset = CasasDataset(_make_events(), cfg, split="train")
    # Pick an anchor late enough that every device has more history events
    # than any cap used in these tests.
    sample = dataset[len(dataset) // 2]
    names = {v: k for k, v in dataset.sensor_vocab.items()}
    counts: dict[str, int] = {}
    for sensor_idx in sample["context_sensor"].tolist():
        counts[names[int(sensor_idx)]] = counts.get(names[int(sensor_idx)], 0) + 1
    return counts


def test_default_cap_applies_without_overrides():
    counts = _context_counts(
        QueryConfig(
            history_window_sec=1200,
            context_max_len=256,
            query_max_len=8,
            query_mode="first",
            query_span_sec=300,
            context_per_device_cap=4,
        )
    )
    assert counts["M001"] == 4
    assert counts["LS001"] == 4


def test_override_reduces_one_device_only():
    counts = _context_counts(
        QueryConfig(
            history_window_sec=1200,
            context_max_len=256,
            query_max_len=8,
            query_mode="first",
            query_span_sec=300,
            context_per_device_cap=8,
            context_per_device_cap_overrides={"M001": 2},
        )
    )
    assert counts["M001"] == 2
    assert counts["LS001"] == 8
