import pathlib
import sys

import pytest
import torch


ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from casas.tslib_adapter import TSLibAdapterConfig, TSLibForecastAdapter


TSLIB_ROOT = ROOT / "external" / "Time-Series-Library"
MODELS = ("DLinear", "TSMixer", "PatchTST", "TimesNet", "TimeMixer")


def _config(model_name: str) -> TSLibAdapterConfig:
    return TSLibAdapterConfig(
        model_name=model_name,
        tslib_root=str(TSLIB_ROOT),
        seq_len=32,
        pred_len=4,
        d_model=16,
        d_ff=32,
        e_layers=1,
        n_heads=2,
        dropout=0.0,
        top_k=2,
        num_kernels=2,
        down_sampling_layers=2,
        patch_len=8,
        patch_stride=4,
    )


def _batch(batch_size: int = 2):
    return {
        "context_value": torch.randn(batch_size, 32, 1),
        "context_mask": torch.zeros(batch_size, 32, dtype=torch.bool),
        "query_time": torch.randn(batch_size, 4),
        "target_reg": torch.randn(batch_size, 4, 1),
    }


@pytest.mark.skipif(not TSLIB_ROOT.exists(), reason="Time-Series-Library is not linked")
@pytest.mark.parametrize("model_name", MODELS)
def test_tslib_models_shape_and_backward(model_name):
    torch.manual_seed(0)
    model = TSLibForecastAdapter(_config(model_name))
    batch = _batch()

    prediction = model(batch)["prediction"]
    assert prediction.shape == (2, 4, 1)
    assert torch.isfinite(prediction).all()

    loss = torch.nn.functional.mse_loss(prediction, batch["target_reg"])
    loss.backward()
    total_grad = sum(
        parameter.grad.abs().sum().item()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    assert total_grad > 0.0


@pytest.mark.skipif(not TSLIB_ROOT.exists(), reason="Time-Series-Library is not linked")
def test_adapter_cannot_read_query_or_target_values():
    torch.manual_seed(1)
    model = TSLibForecastAdapter(_config("DLinear")).eval()
    original = _batch()
    changed = {key: value.clone() for key, value in original.items()}
    changed["query_time"].fill_(123456.0)
    changed["target_reg"].normal_(mean=1000.0, std=100.0)

    with torch.no_grad():
        prediction_a = model(original)["prediction"]
        prediction_b = model(changed)["prediction"]

    torch.testing.assert_close(prediction_a, prediction_b, rtol=0.0, atol=0.0)


@pytest.mark.skipif(not TSLIB_ROOT.exists(), reason="Time-Series-Library is not linked")
def test_adapter_rejects_padded_context():
    model = TSLibForecastAdapter(_config("DLinear"))
    batch = _batch()
    batch["context_mask"][0, -1] = True

    with pytest.raises(ValueError, match="exactly seq_len valid"):
        model(batch)


@pytest.mark.skipif(not TSLIB_ROOT.exists(), reason="Time-Series-Library is not linked")
def test_adapter_left_zero_padding_compacts_and_right_aligns_context():
    cfg = TSLibAdapterConfig(
        model_name="DLinear",
        tslib_root=str(TSLIB_ROOT),
        seq_len=6,
        pred_len=2,
        context_padding_mode="left_zero",
    )
    model = TSLibForecastAdapter(cfg)
    context = torch.tensor([[[1.0], [2.0], [0.0], [3.0], [0.0], [0.0]]])
    batch = {
        "context_value": context,
        "context_mask": torch.tensor([[False, False, True, False, True, True]]),
    }

    aligned = model._validate_context(batch)

    expected = torch.tensor([[[0.0], [0.0], [0.0], [1.0], [2.0], [3.0]]])
    torch.testing.assert_close(aligned, expected)


@pytest.mark.skipif(not TSLIB_ROOT.exists(), reason="Time-Series-Library is not linked")
@pytest.mark.parametrize("model_name", MODELS)
def test_tslib_models_accept_masked_o2o_context(model_name):
    base_cfg = _config(model_name)
    cfg = TSLibAdapterConfig(
        **{**base_cfg.__dict__, "context_padding_mode": "left_zero"}
    )
    model = TSLibForecastAdapter(cfg)
    batch = _batch()
    batch["context_mask"][0, 20:] = True
    batch["context_value"][0, 20:] = 0.0

    prediction = model(batch)["prediction"]
    loss = torch.nn.functional.mse_loss(prediction, batch["target_reg"])
    loss.backward()

    assert prediction.shape == (2, 4, 1)
    assert torch.isfinite(prediction).all()
