# pyright: reportMissingImports=false

import os
import pathlib

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(SRC_DIR))
TWO_TOWER_SRC_DIR = ROOT / "Two-tower" / "src"
if str(TWO_TOWER_SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(TWO_TOWER_SRC_DIR))

from casas.data_module import build_event_query_collate_fn
from casas.dataset import CasasDataset
from casas.dual_tower_model import _load_src_timemixer_class

TimeMixer = _load_src_timemixer_class()


def _sample(context_sensor, query_sensor):
    context_sensor = torch.tensor(context_sensor, dtype=torch.long)
    query_sensor = torch.tensor(query_sensor, dtype=torch.long)
    context_len = context_sensor.numel()
    query_len = query_sensor.numel()
    return {
        "anchor_time": torch.tensor(float(context_len)),
        "context_sensor": context_sensor,
        "context_value": torch.arange(1, context_len + 1, dtype=torch.float32).unsqueeze(-1),
        "context_time": torch.arange(1, context_len + 1, dtype=torch.float64),
        "context_mask": torch.zeros(context_len, dtype=torch.bool),
        "context_aux_mask": torch.zeros(context_len, dtype=torch.bool),
        "query_sensor": query_sensor,
        "query_time": torch.arange(10, 10 + query_len, dtype=torch.float64),
        "query_mask": torch.zeros(query_len, dtype=torch.bool),
        "target_binary": torch.zeros(query_len, 1),
        "target_count": torch.zeros(query_len, 1),
        "target_tte": torch.zeros(query_len, 1),
        "target_reg": torch.arange(1, query_len + 1, dtype=torch.float32).unsqueeze(-1),
        "mask_binary": torch.ones(query_len, dtype=torch.bool),
        "mask_count": torch.ones(query_len, dtype=torch.bool),
        "mask_tte": torch.ones(query_len, dtype=torch.bool),
        "mask_reg": torch.ones(query_len, dtype=torch.bool),
        "loss_mask": torch.ones(query_len, dtype=torch.bool),
    }


def _base_collate(batch):
    pad_values = {
        "context_sensor": 0,
        "context_value": 0.0,
        "context_time": 0.0,
        "context_mask": True,
        "context_aux_mask": False,
        "query_sensor": 0,
        "query_time": 0.0,
        "query_mask": True,
        "target_binary": 0.0,
        "target_count": 0.0,
        "target_tte": 0.0,
        "target_reg": 0.0,
        "mask_binary": False,
        "mask_count": False,
        "mask_tte": False,
        "mask_reg": False,
        "loss_mask": False,
    }
    output = {"anchor_time": torch.stack([sample["anchor_time"] for sample in batch])}
    for key, pad_value in pad_values.items():
        output[key] = pad_sequence(
            [sample[key] for sample in batch],
            batch_first=True,
            padding_value=pad_value,
        )
    return output


def test_event_query_context_is_left_padded_but_query_stays_right_padded():
    collate = build_event_query_collate_fn(_base_collate, context_max_len=6, query_max_len=4)
    batch = collate([
        _sample([4, 5], [7, 8]),
        _sample([1, 2, 3, 4], [9, 10, 11]),
    ])

    assert batch["context_sensor"].tolist() == [
        [0, 0, 0, 0, 4, 5],
        [0, 0, 1, 2, 3, 4],
    ]
    assert batch["context_mask"].tolist() == [
        [True, True, True, True, False, False],
        [True, True, False, False, False, False],
    ]
    assert batch["context_value"][0, :, 0].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 2.0]
    assert batch["query_sensor"].tolist() == [
        [7, 8, 0, 0],
        [9, 10, 11, 0],
    ]
    assert batch["query_mask"].tolist() == [
        [False, False, True, True],
        [False, False, False, True],
    ]


def test_timemixer_short_inputs_are_left_padded_consistently():
    model = TimeMixer(
        data_shape=(8, 1),
        hidden_size=8,
        target_size=1,
        seq_len=8,
        pred_len=4,
    )
    captured = {}
    original = model._TimeMixer__multi_scale_process_inputs

    def capture_input(x_enc, valid_mask=None):
        captured["x_enc"] = x_enc.detach().clone()
        return original(x_enc, valid_mask)

    model._TimeMixer__multi_scale_process_inputs = capture_input
    short_values = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]])
    with torch.no_grad():
        model({"data": short_values})

    assert captured["x_enc"][0, :, 0].tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]

    sensor_scales = model._multi_scale_process_sensor_embeddings(
        {
            "sensor_ids": torch.tensor([[1, 2, 3, 4]]),
            "sensor_mask": torch.zeros(1, 4, dtype=torch.bool),
        },
        short_values.device,
    )
    assert torch.count_nonzero(sensor_scales[0][:, :4]) == 0
    assert torch.count_nonzero(sensor_scales[0][:, 4:]) > 0

    time_scales = model._multi_scale_process_time_embeddings(
        {
            "time_emb": torch.ones(1, 4, 8),
            "time_mask": torch.zeros(1, 4, dtype=torch.bool),
        },
        short_values.device,
    )
    assert torch.count_nonzero(time_scales[0][:, :4]) == 0
    assert torch.all(time_scales[0][:, 4:] == 1)


def test_per_device_history_slots_right_align_valid_events():
    dataset = CasasDataset.__new__(CasasDataset)
    dataset.value_dim = 1
    dataset.sensor_indices = np.array([1, 1, 2], dtype=np.int64)
    dataset.values = np.array([[0.1], [0.2], [0.3]], dtype=np.float32)
    dataset.timestamps = np.array([100.0, 200.0, 300.0], dtype=np.float64)
    base_indices = np.arange(3, dtype=np.int64)
    sensor_ids = np.array([1, 2], dtype=np.int64)

    dataset.per_device_event_order = "time"
    _, _, _, indices, mask = dataset._build_per_device_slots(base_indices, sensor_ids, 2, "last")
    assert indices.tolist() == [-1, 0, 1, 2]
    assert mask.tolist() == [True, False, False, False]

    _, _, _, indices, mask = dataset._build_per_device_slots(base_indices, sensor_ids, 2, "first")
    assert indices.tolist() == [0, 1, 2, -1]
    assert mask.tolist() == [False, False, False, True]

    dataset.per_device_event_order = "device"
    _, _, _, indices, mask = dataset._build_per_device_slots(base_indices, sensor_ids, 2, "last")
    assert indices.tolist() == [0, 1, -1, 2]
    assert mask.tolist() == [False, False, True, False]
