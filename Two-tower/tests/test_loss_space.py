from dataclasses import replace
import torch
import pytest
from casas.flow_matching import FlowConfig
from test_flow import fixture_model


def test_fixed_scale_loss_and_gradient(data, monkeypatch):
    _, dm, model = fixture_model(data)
    batch = next(iter(dm.test_dataloader()))
    condition = model.encode(batch)
    valid = condition.valid
    std = torch.linspace(.2, 3., valid.numel()).reshape(valid.shape)
    # Deliberately poison padding: it must never enter the objective.
    std[~valid] = float('nan')
    condition = condition._replace(std=std)
    velocity = torch.randn(valid.shape, requires_grad=True)
    monkeypatch.setattr(model.head, 'velocity', lambda *args: velocity)
    noise = torch.full(valid.shape, .37)
    time = torch.full(valid.shape[:1], .6)
    y = model.normalize_target(batch, condition)
    model.cfg = replace(model.cfg, loss_space='fixed_train_z')
    loss, _ = model.loss(batch, condition, noise=noise, time=time)
    # Independent coordinate derivation: subtract the physical path endpoints.
    source = condition.mean[valid] + std[valid] * noise[valid]
    target = batch['target_reg'].squeeze(-1)[valid]
    expected = (std[valid]*velocity[valid] - (target-source)).square().mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    expected_grad = torch.zeros_like(velocity)
    expected_grad[valid] = 2 * std[valid].square() * (velocity.detach()[valid] - (y-noise)[valid]) / valid.sum()
    torch.testing.assert_close(velocity.grad, expected_grad)
    # Shifting both data and mean leaves the velocity objective unchanged.
    shifted = dict(batch, target_reg=batch['target_reg'] + 7.)
    shifted_condition = condition._replace(mean=condition.mean + 7.)
    shifted_loss, _ = model.loss(shifted, shifted_condition, noise=noise, time=time)
    torch.testing.assert_close(loss, shifted_loss)


def test_unit_scales_and_sampling_invariant(data):
    _, dm, model = fixture_model(data)
    model.eval()
    batch = next(iter(dm.test_dataloader()))
    condition = model.encode(batch)
    condition = condition._replace(std=torch.ones_like(condition.std))
    noise = torch.randn(condition.valid.shape)
    time = torch.full(condition.valid.shape[:1], .4)
    sample_noise = torch.randn(condition.valid.shape[0], model.cfg.num_samples, condition.valid.shape[1])
    original_loss, _ = model.loss(batch, condition, noise=noise, time=time)
    original = model.sample(batch, initial_noise=sample_noise)
    model.cfg = replace(model.cfg, loss_space='fixed_train_z')
    new_loss, _ = model.loss(batch, condition, noise=noise, time=time)
    new = model.sample(batch, initial_noise=sample_noise)
    torch.testing.assert_close(new_loss, original_loss, rtol=0, atol=0)
    torch.testing.assert_close(new['samples'], original['samples'], rtol=0, atol=0)


def test_invalid_loss_space():
    with pytest.raises(ValueError, match='loss_space'):
        FlowConfig(loss_space='raw')
