import os
import pathlib

import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "Two-tower" / "src"
if str(SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(SRC_DIR))

from casas.dataset import CasasDataset, QueryConfig


def test_anchor_interval_keeps_one_eligible_anchor_per_time_bin():
    events = pd.DataFrame(
        {
            "ts": pd.date_range("2020-01-01", periods=11, freq="min"),
            "d_name": ["LS001"] * 11,
            "d_value": [1.0] * 11,
        }
    )
    dataset = CasasDataset(
        events,
        QueryConfig(
            history_window_sec=60,
            query_span_sec=60,
            context_max_len=10,
            query_max_len=10,
            context_sensors=["LS001"],
            query_sensors=["LS001"],
            anchor_interval_sec=300,
        ),
        split="train",
    )

    # E0.2 日历对齐后时间原点是首事件所在周的周一 00:00，断言用相对首事件的偏移。
    base = dataset.timestamps[0]
    anchor_offsets = (dataset.timestamps[dataset.anchor_indices] - base).astype(int).tolist()
    assert anchor_offsets == [60, 300]
