import os
import pathlib

import pandas as pd


ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "Two-tower" / "src"
if str(SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(SRC_DIR))

from prepare_casas_multitype_v2 import device_function, filter_eligible_devices


def test_device_function_classifies_protocol_v2_prefixes():
    assert device_function("LS001") == "light"
    assert device_function("T101") == "temperature"
    assert device_function("M001") == "motion"
    assert device_function("MA001") == "motion_area"
    assert device_function("D002") == "door"
    assert device_function("L006") == "lamp"
    assert device_function("BATP001") is None


def test_protocol_v2_keeps_continuous_targets_and_binary_context():
    events = pd.DataFrame(
        {
            "ts": pd.date_range("2020-01-01", periods=12, freq="min"),
            "d_name": ["LS001"] * 3 + ["T101"] * 3 + ["M001"] * 3 + ["D001"] * 3,
            "d_func": ["light"] * 3
            + ["temperature"] * 3
            + ["motion"] * 3
            + ["door"] * 3,
            "role": ["query"] * 6 + ["context"] * 6,
            "d_value": [1.0, 2.0, 3.0, 22.0, 23.0, 24.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        }
    )

    selected, manifest = filter_eligible_devices(
        events,
        min_context_events=3,
        min_light_query_events=3,
        min_temperature_query_events=3,
    )

    assert sorted(manifest["query_devices"]) == ["LS001", "T101"]
    assert sorted(manifest["context_devices"]) == ["D001", "LS001", "M001", "T101"]
    assert set(selected["d_name"]) == {"LS001", "T101", "M001", "D001"}
