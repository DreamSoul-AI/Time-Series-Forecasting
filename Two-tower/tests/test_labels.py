import os
import pathlib

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(SRC_DIR))

from casas.dataset import CasasDataset, QueryConfig, casas_collate_fn
from casas.task import apply_task_config


def build_mock_events():
    # 时间以 1970-01-05（周一）为 origin：E0.2 日历对齐后数据集原点是首事件所在周的
    # 周一 00:00，从周一开始可使 dataset.timestamps 与这里的秒数一致。
    timestamps = np.array([0, 60, 120, 180, 240, 300, 360, 420, 480, 540, 600, 660], dtype=float)
    sensors = ["S1", "S2", "S1", "S2", "S1", "S1", "S2", "S1", "S2", "S1", "S2", "S1"]
    values = np.arange(len(timestamps), dtype=float)
    return pd.DataFrame({
        "ts": pd.to_datetime(timestamps, unit="s", origin="1970-01-05"),
        "d_name": sensors,
        "d_value": values,
    })


def test_labels_consistency():
    events = build_mock_events()
    cfg = QueryConfig(
        history_window_sec=180,
        context_max_len=10,
        query_max_len=3,
        count_delta=180,
        query_mode="grid",
        query_span_sec=180,
        binary_threshold=5.5,
        min_queries=2,
        seed=42,
    )

    dataset = CasasDataset(events, cfg, split="eval")
    sample = dataset[0]

    query_sensor = sample["query_sensor"].numpy()
    query_time = sample["query_time"].numpy()
    target_reg = sample["target_reg"].numpy().squeeze(-1)
    target_binary = sample["target_binary"].numpy().squeeze(-1)
    target_count = sample["target_count"].numpy().squeeze(-1)
    mask_count = sample["mask_count"].numpy()
    target_tte = sample["target_tte"].numpy().squeeze(-1)
    mask_tte = sample["mask_tte"].numpy()

    np.testing.assert_array_equal(query_sensor, np.array([0, 0, 1], dtype=np.int64))
    np.testing.assert_allclose(query_time, np.array([240.0, 300.0, 360.0], dtype=np.float32))
    np.testing.assert_allclose(target_reg, np.array([4.0, 5.0, 6.0], dtype=np.float32))
    np.testing.assert_allclose(target_binary, np.array([0.0, 0.0, 1.0], dtype=np.float32))

    sensor_timestamps = dataset.sensor_timestamps
    for i, (qt, sensor_idx) in enumerate(zip(query_time, query_sensor)):
        if not mask_count[i]:
            continue
        timestamps = sensor_timestamps[int(sensor_idx)]
        count_expected = ((timestamps >= qt) & (timestamps < qt + cfg.count_delta)).sum()
        assert target_count[i] == count_expected

    for i, (qt, sensor_idx) in enumerate(zip(query_time, query_sensor)):
        if not mask_tte[i]:
            continue
        timestamps = sensor_timestamps[int(sensor_idx)]
        next_idx = np.searchsorted(timestamps, qt, side="right")
        assert next_idx < len(timestamps)
        tte_expected = np.log(timestamps[next_idx] - qt)
        np.testing.assert_allclose(target_tte[i], tte_expected)


def test_collate_padding():
    events = build_mock_events()
    cfg = QueryConfig(
        history_window_sec=180,
        context_max_len=10,
        query_max_len=3,
        count_delta=180,
        query_mode="grid",
        query_span_sec=180,
        binary_threshold=5.5,
        min_queries=2,
        seed=42,
    )

    dataset = CasasDataset(events, cfg, split="eval")
    batch = [dataset[0], dataset[1]]
    collated = casas_collate_fn(batch)

    assert collated["context_sensor"].shape[0] == 2
    assert collated["query_sensor"].shape[0] == 2
    assert collated["query_time"].shape[0] == 2
    assert collated["context_mask"].dtype == torch.bool
    assert collated["query_mask"].dtype == torch.bool


def test_per_device_context_and_query_slots_with_padding():
    events = pd.DataFrame({
        "ts": pd.to_datetime([0, 30, 60, 90, 120, 150, 180, 240, 360, 390, 420, 480], unit="s", origin="1970-01-05"),
        "d_name": ["S1", "S2", "S1", "S2", "S1", "S2", "S1", "S1", "S1", "S2", "S1", "S1"],
        "d_value": np.arange(12, dtype=float),
    })
    cfg = QueryConfig(
        history_window_sec=180,
        context_max_len=4,
        query_max_len=4,
        query_span_sec=300,
        query_mode="first",
        count_delta=60,
        min_queries=1,
        context_per_device_cap=2,
        query_per_device_cap=2,
    )

    dataset = CasasDataset(events, cfg, split="eval")
    sample = dataset[0]
    collated = casas_collate_fn([sample])

    # First valid anchor is t=180. Default order merges selected events by global time.
    np.testing.assert_array_equal(sample["context_sensor"].numpy(), np.array([0, 1, 0, 1]))
    np.testing.assert_allclose(sample["context_time"].numpy(), np.array([60.0, 90.0, 120.0, 150.0]))
    np.testing.assert_array_equal(sample["context_slot_mask"].numpy(), np.array([False, False, False, False]))

    np.testing.assert_array_equal(sample["query_sensor"].numpy()[:3], np.array([0, 0, 1]))
    np.testing.assert_allclose(sample["query_time"].numpy(), np.array([240.0, 360.0, 390.0, 0.0]))
    np.testing.assert_array_equal(sample["query_slot_mask"].numpy(), np.array([False, False, False, True]))
    np.testing.assert_array_equal(sample["mask_reg"].numpy(), np.array([True, True, True, False]))

    np.testing.assert_array_equal(collated["query_mask"][0].numpy(), sample["query_slot_mask"].numpy())
    np.testing.assert_array_equal(collated["context_mask"][0].numpy(), sample["context_slot_mask"].numpy())


def test_per_device_slots_can_use_device_blocks():
    events = pd.DataFrame({
        "ts": pd.to_datetime([0, 30, 60, 90, 120, 150, 180, 240, 360, 390, 420, 480], unit="s", origin="1970-01-05"),
        "d_name": ["S1", "S2", "S1", "S2", "S1", "S2", "S1", "S1", "S1", "S2", "S1", "S1"],
        "d_value": np.arange(12, dtype=float),
    })
    cfg = QueryConfig(
        history_window_sec=180,
        context_max_len=4,
        query_max_len=4,
        query_span_sec=300,
        query_mode="first",
        count_delta=60,
        min_queries=1,
        context_per_device_cap=2,
        query_per_device_cap=2,
        per_device_event_order="device_block",
    )

    dataset = CasasDataset(events, cfg, split="eval")
    sample = dataset[0]

    np.testing.assert_array_equal(sample["context_sensor"].numpy(), np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(sample["context_time"].numpy(), np.array([60.0, 120.0, 90.0, 150.0]))
    np.testing.assert_array_equal(sample["context_slot_mask"].numpy(), np.array([False, False, False, False]))

    np.testing.assert_array_equal(sample["query_sensor"].numpy(), np.array([0, 0, 1, 1]))
    np.testing.assert_allclose(sample["query_time"].numpy(), np.array([240.0, 360.0, 390.0, 0.0]))
    np.testing.assert_array_equal(sample["query_slot_mask"].numpy(), np.array([False, False, False, True]))
    np.testing.assert_array_equal(sample["mask_reg"].numpy(), np.array([True, True, True, False]))




def test_group_key_keeps_house_isolated_with_overlapping_timestamps():
    rows = []
    for house in ("hh101", "hh103"):
        for seconds, value in zip([0, 60, 120, 180, 240], range(5)):
            rows.append({
                "ts": pd.to_datetime(seconds, unit="s", origin="1970-01-05"),
                "house": house,
                "d_name": f"{house}:LS001",
                "d_value": float(value),
            })
    events = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
    cfg = QueryConfig(
        history_window_sec=60,
        context_max_len=10,
        query_max_len=2,
        count_delta=60,
        query_mode="first",
        query_span_sec=60,
        min_queries=1,
        group_key="house",
    )

    dataset = CasasDataset(events, cfg, split="eval")
    id_to_name = {idx: name for name, idx in dataset.sensor_vocab.items()}
    group_id_to_name = {idx: name for name, idx in dataset.group_vocab.items()}

    for sample_idx in range(min(4, len(dataset))):
        anchor_idx = dataset.anchor_indices[sample_idx]
        anchor_house = group_id_to_name[int(dataset.group_indices[anchor_idx])]
        sample = dataset[sample_idx]

        context_names = [id_to_name[int(idx)] for idx in sample["context_sensor"].numpy()]
        query_names = [id_to_name[int(idx)] for idx in sample["query_sensor"].numpy()]
        assert context_names
        assert query_names
        assert all(name.startswith(f"{anchor_house}:") for name in context_names)
        assert all(name.startswith(f"{anchor_house}:") for name in query_names)


def test_group_key_uses_per_house_time_bounds():
    rows = []
    for seconds in [0, 60, 120, 180, 240]:
        rows.append({
            "ts": pd.to_datetime(seconds, unit="s", origin="1970-01-05"),
            "house": "short",
            "d_name": "short:LS001",
            "d_value": float(seconds),
        })
    for seconds in [0, 60, 120, 180, 240, 300, 360, 420, 480]:
        rows.append({
            "ts": pd.to_datetime(seconds, unit="s", origin="1970-01-05"),
            "house": "long",
            "d_name": "long:LS001",
            "d_value": float(seconds),
        })
    events = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)
    cfg = QueryConfig(
        history_window_sec=120,
        context_max_len=10,
        query_max_len=2,
        count_delta=180,
        query_mode="first",
        query_span_sec=120,
        min_queries=1,
        group_key="house",
    )

    dataset = CasasDataset(events, cfg, split="eval")
    group_id_to_name = {idx: name for name, idx in dataset.group_vocab.items()}
    anchors_by_house = {}
    for anchor_idx in dataset.anchor_indices:
        house = group_id_to_name[int(dataset.group_indices[anchor_idx])]
        anchors_by_house.setdefault(house, []).append(float(dataset.timestamps[anchor_idx]))

    assert anchors_by_house["short"] == [120.0]
    assert anchors_by_house["long"] == [120.0, 180.0, 240.0, 300.0, 360.0]

    short_sample_idx = next(
        i for i, anchor_idx in enumerate(dataset.anchor_indices)
        if group_id_to_name[int(dataset.group_indices[anchor_idx])] == "short"
    )
    short_sample = dataset[short_sample_idx]
    np.testing.assert_array_equal(short_sample["mask_count"].numpy(), np.array([False, False]))


def test_many_to_many_task_sets_all_sensors_and_group_key():
    cfg = {
        "task": {
            "mode": "many_to_many",
            "group_key": "house",
        },
        "query_config": {},
    }
    query_cfg = apply_task_config(cfg, QueryConfig())

    assert query_cfg.context_sensors is None
    assert query_cfg.query_sensors is None
    assert query_cfg.group_key == "house"


def test_many_to_one_task_targets_one_query_sensor():
    cfg = {
        "task": {
            "mode": "m2o",
            "target_sensor": "S2",
            "selected_sensors": ["S1", "S2", "S3"],
            "group_key": "house",
        },
        "query_config": {},
    }
    query_cfg = apply_task_config(cfg, QueryConfig())

    assert query_cfg.context_sensors == ["S1", "S2", "S3"]
    assert query_cfg.query_sensors == ["S2"]
    assert query_cfg.anchor_context_sensors == ["S1", "S2", "S3"]
    assert query_cfg.group_key == "house"


def test_one_to_one_task_keeps_m2m_anchor_pool():
    cfg = {
        "task": {
            "mode": "o2o",
            "target_sensor": "S2",
            "selected_sensors": ["S1", "S2", "S3"],
        },
        "query_config": {},
    }
    query_cfg = apply_task_config(cfg, QueryConfig())

    assert query_cfg.context_sensors == ["S2"]
    assert query_cfg.query_sensors == ["S2"]
    assert query_cfg.anchor_context_sensors == ["S1", "S2", "S3"]


def test_one_to_one_without_selected_sensors_uses_all_anchor_context():
    cfg = {
        "task": {
            "mode": "o2o",
            "target_sensor": "S2",
        },
        "query_config": {},
    }
    query_cfg = apply_task_config(cfg, QueryConfig())

    assert query_cfg.context_sensors == ["S2"]
    assert query_cfg.query_sensors == ["S2"]
    assert query_cfg.anchor_context_sensors == []


def test_one_to_one_keeps_anchor_when_target_context_is_empty():
    events = pd.DataFrame({
        "ts": pd.to_datetime([0, 60, 120, 180, 210, 300], unit="s", origin="1970-01-05"),
        "d_name": ["S2", "S1", "S1", "S1", "S2", "S1"],
        "d_value": np.arange(6, dtype=float),
    })
    cfg = QueryConfig(
        history_window_sec=60,
        context_max_len=2,
        query_max_len=1,
        query_span_sec=120,
        query_mode="first",
        count_delta=60,
        min_queries=1,
        context_per_device_cap=1,
        query_per_device_cap=1,
        context_sensors=["S2"],
        query_sensors=["S2"],
        anchor_context_sensors=["S1", "S2"],
    )

    dataset = CasasDataset(events, cfg, split="eval")
    anchor_times = [float(dataset.timestamps[idx]) for idx in dataset.anchor_indices]
    assert 120.0 in anchor_times

    sample_idx = anchor_times.index(120.0)
    sample = dataset[sample_idx]
    id_to_name = {idx: name for name, idx in dataset.sensor_vocab.items()}

    assert id_to_name[int(sample["query_sensor"][0])] == "S2"
    assert bool(sample["query_slot_mask"][0]) is False
    assert bool(sample["context_slot_mask"][0]) is True


def test_reserved_task_modes_fail_explicitly():
    cfg = {"task": {"mode": "one_to_many"}}
    try:
        apply_task_config(cfg, QueryConfig())
    except NotImplementedError as exc:
        assert "many_to_many" in str(exc)
        assert "one_to_one" in str(exc)
    else:
        raise AssertionError("reserved task mode should fail explicitly")
