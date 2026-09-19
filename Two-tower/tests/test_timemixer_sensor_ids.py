# pyright: reportMissingImports=false

import os
import pathlib

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(SRC_DIR))
TWO_TOWER_SRC_DIR = ROOT / "Two-tower" / "src"
if str(TWO_TOWER_SRC_DIR) not in os.sys.path:
    os.sys.path.append(str(TWO_TOWER_SRC_DIR))

from casas.dual_tower_model import _load_src_timemixer_class
from casas.dual_tower_model import DualTowerConfig, DualTowerModel
from casas.time_features import TimeFeatureConfig, TimeFeatureEncoder

TimeMixer = _load_src_timemixer_class()


def test_timemixer_accepts_sensor_ids():
    torch.manual_seed(0)

    model = TimeMixer(
        data_shape=(8, 1),
        hidden_size=8,
        target_size=1,
        seq_len=8,
        pred_len=4,
    )

    sensor_ids = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]], dtype=torch.long)
    sensor_mask = torch.tensor([[False, False, False, False, True, True, True, True]])
    context_time = torch.tensor([[0.0, 1.0, 2.0, 4.0, 0.0, 0.0, 0.0, 0.0]])
    time_encoder = TimeFeatureEncoder(
        TimeFeatureConfig(
            d_model=8,
            rff_dim=4,
            rff_scale=0.01,
            mlp_hidden_dim=8,
        )
    )
    time_emb = time_encoder(
        context_time,
        anchor_time=torch.tensor([5.0]),
        key_padding_mask=sensor_mask,
    )

    emb_scales = model._multi_scale_process_sensor_embeddings(
        {"sensor_ids": sensor_ids, "sensor_mask": sensor_mask},
        sensor_ids.device,
    )
    time_scales = model._multi_scale_process_time_embeddings(
        {"time_emb": time_emb, "time_mask": sensor_mask},
        sensor_ids.device,
    )

    assert [tuple(scale.shape) for scale in emb_scales] == [
        (1, 8, 8),
        (1, 4, 8),
        (1, 2, 8),
        (1, 1, 8),
    ]
    assert [tuple(scale.shape) for scale in time_scales] == [
        (1, 8, 8),
        (1, 4, 8),
        (1, 2, 8),
        (1, 1, 8),
    ]
    assert torch.count_nonzero(emb_scales[0][:, 4:, :]) == 0
    assert torch.count_nonzero(emb_scales[1][:, 2:, :]) == 0
    assert torch.count_nonzero(time_scales[0][:, 4:, :]) == 0
    assert torch.count_nonzero(time_scales[1][:, 2:, :]) == 0

    outputs = model(
        {
            "data": torch.randn(1, 8, 1),
            "sensor_ids": sensor_ids,
            "sensor_mask": sensor_mask,
            "time_emb": time_emb,
            "time_mask": sensor_mask,
        }
    )

    assert outputs["predicted_steps"].shape == (1, 4, 1)


def test_dual_tower_cross_attention_forward():
    torch.manual_seed(0)

    cfg = DualTowerConfig(
        num_sensors=8,
        d_model=8,
        pred_len=4,
        context_max_len=8,
        context_backbone="timemixer_full",
        query_mlp_hidden=8,
        query_mlp_layers=2,
        rff_dim=4,
        rff_scale=0.01,
        attention_heads=2,
    )
    model = DualTowerModel(cfg)

    batch = {
        "anchor_time": torch.tensor([8.0]),
        "context_sensor": torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]], dtype=torch.long),
        "context_value": torch.randn(1, 8, 1),
        "context_time": torch.tensor([[0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0]]),
        "context_mask": torch.tensor([[False, False, False, False, True, True, True, True]]),
        "query_sensor": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        "query_time": torch.tensor([[9.0, 10.0, 11.0, 12.0]]),
        "query_mask": torch.tensor([[False, False, False, False]]),
    }
    outputs = model(batch)

    assert outputs["prediction"].shape == (1, 4, 1)
    assert outputs["context_hidden"].shape == (1, 8, 8)
    assert outputs["query_vec"].shape == (1, 4, 8)
    assert outputs["interaction"].shape == (1, 4, 8)
