import pytest
import torch

from casas.losses import LossConfig, MultiTaskLoss


def _regression_loss(kind: str) -> torch.Tensor:
    criterion = MultiTaskLoss(
        LossConfig(
            binary_weight=0.0,
            count_weight=0.0,
            tte_weight=0.0,
            reg_weight=1.0,
            regression_loss=kind,
        )
    )
    loss, _ = criterion(
        preds={"reg": torch.tensor([[[1.0], [4.0]]])},
        targets={"target_reg": torch.tensor([[[0.0], [2.0]]])},
        masks={"mask_reg": torch.tensor([[True, True]])},
    )
    return loss


def test_regression_loss_defaults_to_mae():
    assert _regression_loss("mae").item() == pytest.approx(1.5)


def test_regression_loss_supports_mse():
    assert _regression_loss("mse").item() == pytest.approx(2.5)


def test_regression_loss_rejects_unknown_kind():
    with pytest.raises(ValueError, match="regression_loss"):
        MultiTaskLoss(LossConfig(regression_loss="huber"))
