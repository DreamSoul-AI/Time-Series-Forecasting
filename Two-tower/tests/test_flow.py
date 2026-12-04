from copy import deepcopy
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

import train
from casas.flow_matching import FlowConfig, FlowCondition, FlowForecaster, QueryFlowHead
from casas.sample_device_normalization import normalize_context, restore_queries
from train_flow import build_model, evaluate, preflight, train_epoch, validate_config

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def fixture_model(data):
    cfg = yaml.safe_load((ROOT / 'configs/flow_velocity.yml').read_text())
    cfg['dataset'].update(vars(data))
    cfg['query_config'].update(history_window_sec=180, query_span_sec=180,
                              context_max_len=16, query_max_len=8,
                              context_sensors=None, query_sensors=None)
    cfg['model'].update(context_max_len=16, pred_len=8, timemixer_pred_len=8,
                        d_model=8, query_mlp_hidden=8, device_embedding_mode='learned')
    cfg['flow'].update(width=16, depth=2, condition_per_query=4, num_samples=4,
                      sampling_steps=3, sample_chunk_size=2, time_dim=8, loss_space='sample_device')
    cfg['train'].update(device='cpu', epochs=1, log_interval=100)
    validate_config(cfg)
    dm = train.create_data_module(cfg)
    dm.setup()
    train.set_random_seed(2)
    model = build_model(cfg, dm, torch.device('cpu'))
    return cfg, dm, model


def test_config_changes_only_authorized_axes():
    cfg = yaml.safe_load((ROOT / 'configs/flow_velocity.yml').read_text())
    baseline = yaml.safe_load((ROOT / 'configs/B_reference.yml').read_text())
    validate_config(cfg)
    restored = deepcopy(cfg)
    restored.pop('flow')
    restored['experiment_note'] = baseline.get('experiment_note')
    if 'experiment_note' not in baseline:
        restored.pop('experiment_note')
    restored['checkpoint']['dir'] = baseline['checkpoint']['dir']
    restored['model'].pop('last_strategy')
    assert restored == baseline


def test_encoder_matches_original_readout_and_never_uses_labels(data):
    cfg, dm, model = fixture_model(data)
    model.eval()
    # Avoid a vacuous check at B's zero-initialized readout (h would be zero
    # for every history). Exercise actual device/time/history-dependent h.
    with torch.no_grad():
        model.backbone.metadata_hyper_linear.weight.normal_(std=.01)
        model.backbone.metadata_hyper_linear.bias.normal_(std=.01)
    b = next(iter(dm.test_dataloader()))
    condition = model.encode(b)
    projected = model.backbone.context_tower.scale0_projection(condition.hidden)
    _, stats = normalize_context(b, len(dm.sensor_vocab))
    restored = restore_queries(projected, b, stats)
    torch.testing.assert_close(restored, model.backbone(b)['prediction'])
    changed = deepcopy(b)
    changed['target_reg'].fill_(float('nan'))
    changed['mask_reg'].logical_not_()
    # Padded IDs and values cannot alter valid conditions.
    for prefix in ('context', 'query'):
        mask = changed[prefix + '_mask']
        changed[prefix + '_sensor'][mask] = -1000
        changed[prefix + '_time'][mask] = float('nan')
    changed['context_value'][changed['context_mask']] = float('nan')
    other = model.encode(changed)
    for left, right in zip(condition, other):
        torch.testing.assert_close(left, right)
    noise = torch.randn(b['query_sensor'].shape[0], 4, 8)
    a = model.sample(b, initial_noise=noise)
    c = model.sample(changed, initial_noise=noise)
    torch.testing.assert_close(a['samples'], c['samples'])


def test_velocity_objective_uses_normalized_target_and_correct_sign(data):
    cfg, dm, model = fixture_model(data)
    b = next(iter(dm.test_dataloader()))
    condition = model.encode(b)
    y = model.normalize_target(b, condition)
    expected = ((b['target_reg'].squeeze(-1) - condition.mean) / condition.std)
    torch.testing.assert_close(y[condition.valid], expected[condition.valid])
    with torch.no_grad():
        model.head.output.weight.zero_()
        model.head.output.bias.zero_()
    noise = torch.ones_like(y) * .37
    t = torch.full((y.shape[0],), .6)
    loss, detail = model.loss(b, condition, noise=noise, time=t)
    torch.testing.assert_close(loss, (y - noise)[condition.valid].square().mean())
    # A fake endpoint target y (the published-code discrepancy) would differ.
    assert not torch.isclose(loss, y[condition.valid].square().mean())
    assert detail['valid_queries'] == int(condition.valid.sum())


def test_euler_oracle_and_exactly_one_inverse(data, monkeypatch):
    cfg, dm, model = fixture_model(data)
    model.eval()
    b = next(iter(dm.test_dataloader()))
    condition = model.encode(b)
    normalized_y = model.normalize_target(b, condition)
    noise = torch.ones(normalized_y.shape[0], 1, 8) * .3
    velocity = normalized_y - noise[:, 0]
    monkeypatch.setattr(model.head, 'velocity', lambda x, t, c, valid: velocity.masked_fill(~valid, 0))
    out = model.sample(b, condition, num_samples=1, steps=7, initial_noise=noise)
    torch.testing.assert_close(out['prediction'][condition.valid], b['target_reg'][condition.valid], atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(out['prediction'][~condition.valid]) == 0


def test_padding_nan_invariance_and_cross_query_dependence():
    torch.manual_seed(7)
    head = QueryFlowHead(4, 8, FlowConfig(width=16, depth=2, condition_per_query=4, time_dim=8))
    valid = torch.tensor([[True, True, False, False]])
    h = torch.randn(1, 4, 8)
    x = torch.randn(1, 4, requires_grad=True)
    c = head.prepare_condition(h, valid)
    v = head.velocity(x, torch.tensor([.5]), c, valid)
    hp, xp = h.clone(), x.detach().clone()
    hp[~valid] = float('nan')
    xp[~valid] = float('nan')
    vp = head.velocity(xp, torch.tensor([.5]), head.prepare_condition(hp, valid), valid)
    torch.testing.assert_close(v, vp)
    v[0, 0].backward()
    assert x.grad[0, 1].abs() > 0  # joint generation, not factorized scalar heads
    assert x.grad[0, 2:].abs().sum() == 0


def test_shared_backbone_gradients_and_unused_old_output_head(data):
    cfg, dm, model = fixture_model(data)
    result = preflight(model, dm, torch.device('cpu'))
    assert result['gradient_l1']['head.'] > 0
    assert result['gradient_l1']['backbone.metadata_'] > 0
    b = next(iter(dm.train_dataloader()))
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # Preserve B's zero readout initialization. After its first update, the
    # same FM loss must propagate through both towers, not only the new head.
    loss, _ = model.loss(b)
    loss.backward()
    optimizer.step()
    model.zero_grad(set_to_none=True)
    loss, _ = model.loss(b)
    loss.backward()
    for prefix in ('backbone.context_tower.', 'backbone.query_tower.', 'backbone.metadata_'):
        assert sum(float(p.grad.abs().sum()) for n, p in model.named_parameters()
                   if n.startswith(prefix) and p.grad is not None) > 0
    for p in model.backbone.context_tower.timemixer_backbone.timemixer.projection_layer.parameters():
        assert p.grad is None
    norms = model.backbone.context_tower.timemixer_backbone.timemixer.normalize_layers
    assert all(not n.enabled for n in norms)


def test_partial_labels_rejected_and_padding_labels_ignored(data):
    cfg, dm, model = fixture_model(data)
    b = next(iter(dm.test_dataloader()))
    condition = model.encode(b)
    altered = deepcopy(b)
    altered['target_reg'][~condition.valid] = float('nan')
    torch.testing.assert_close(model.normalize_target(b, condition), model.normalize_target(altered, condition))
    first = condition.valid.nonzero()[0]
    altered['mask_reg'][first[0], first[1]] = False
    with pytest.raises(ValueError, match='labels for every'):
        model.loss(altered, condition)


def test_empty_flow_mask_and_stats_fallback(data):
    _, dm, model = fixture_model(data)
    b = next(iter(dm.test_dataloader()))
    shape = b['query_sensor'].shape
    cond = FlowCondition(torch.zeros(*shape, 8), torch.zeros(shape, dtype=torch.bool),
                         torch.zeros(shape), torch.ones(shape))
    empty = dict(b, mask_reg=torch.zeros_like(b['mask_reg']))
    assert model.loss(empty, cond)[0] is None
    model.eval()
    assert torch.count_nonzero(model.sample(empty, cond)['samples']) == 0
    # Inherited B fallback: 0/1 observation -> identity; constant >=2 -> center only.
    mini = dict(context_value=torch.tensor([[[2.], [2.], [9.]]]),
                context_sensor=torch.tensor([[0, 0, 1]]), context_mask=torch.zeros(1, 3, dtype=torch.bool))
    _, stats = normalize_context(mini, 3)
    torch.testing.assert_close(stats.mean, torch.tensor([[2., 0., 0.]]))
    torch.testing.assert_close(stats.std, torch.ones(1, 3))


def test_sampling_chunk_size_does_not_change_draws(data):
    _, dm, model = fixture_model(data)
    b = next(iter(dm.test_dataloader()))
    model.eval()
    c = model.encode(b)
    noise = torch.randn(c.valid.shape[0], 5, 8)
    a = model.sample(b, c, num_samples=5, initial_noise=noise)['samples']
    model.cfg = replace(model.cfg, sample_chunk_size=5)
    z = model.sample(b, c, num_samples=5, initial_noise=noise)['samples']
    torch.testing.assert_close(a, z)


def test_evaluation_reproducible_and_does_not_consume_training_rng(data, tmp_path):
    cfg, dm, model = fixture_model(data)
    rng = torch.get_rng_state().clone()
    a = evaluate(model, dm.val_dataloader(), dm, torch.device('cpu'), 17, tmp_path / 'pred.csv.gz')
    torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
    z = evaluate(model, dm.val_dataloader(), dm, torch.device('cpu'), 17)
    a.pop('seconds'); z.pop('seconds')
    assert a == z
    assert a['groups']['all']['n'] > 0
    assert a['empirical_crps_train_z'] >= -1e-6
    with gzip.open(tmp_path / 'pred.csv.gz', 'rt') as f:
        assert len(f.readlines()) - 1 == a['groups']['all']['n']


def test_optimizer_skip_does_not_move_parameters_or_momentum(data):
    cfg, dm, model = fixture_model(data)
    b = next(iter(dm.train_dataloader()))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=.05)
    train_epoch(model, [b], optimizer, torch.device('cpu'), 1)
    before = deepcopy(model.state_dict())
    opt_before = deepcopy(optimizer.state_dict())
    empty = dict(b, mask_reg=torch.zeros_like(b['mask_reg']))
    with pytest.raises(ValueError, match='no supervised'):
        train_epoch(model, [empty], optimizer, torch.device('cpu'), 2)
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    for key, state in opt_before['state'].items():
        for name, value in state.items():
            torch.testing.assert_close(optimizer.state_dict()['state'][key][name], value, rtol=0, atol=0)


@pytest.mark.parametrize('loss_space', ['sample_device', 'fixed_train_z'])
def test_cli_one_epoch_checkpoint_reload_and_export(data, tmp_path, loss_space):
    cfg, dm, model = fixture_model(data)
    cfg['flow']['loss_space'] = loss_space
    cfg['checkpoint']['dir'] = str(tmp_path / 'output')
    cfg_path = tmp_path / 'tiny.yml'
    cfg_path.write_text(yaml.safe_dump(cfg))
    command = [sys.executable, str(ROOT / 'src/train_flow.py'), '--config', str(cfg_path)]
    run = subprocess.run(command + ['--train'], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    summary = json.loads((tmp_path / 'output/training_summary.json').read_text())
    assert summary['status'] == 'completed' and summary['actual_epochs'] == 1
    checkpoint = tmp_path / 'output/checkpoints/best_model.pt'
    run = subprocess.run(command + ['--evaluate', str(checkpoint), '--output', str(tmp_path / 'reloaded')],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    reloaded = json.loads((tmp_path / 'reloaded/test_metrics.json').read_text())
    assert reloaded['flow_loss_space'] == loss_space
    assert reloaded['groups'] == summary['exports']['test']['groups']
    # Training refuses to overwrite an existing run.
    run = subprocess.run(command + ['--train'], capture_output=True, text=True)
    assert run.returncode != 0 and 'FileExistsError' in run.stderr


def test_full_length_head_shape():
    head = QueryFlowHead(548, 64, FlowConfig())
    h = torch.randn(2, 548, 64)
    valid = torch.arange(548)[None, :] < torch.tensor([[25], [548]])
    out = head.velocity(torch.randn(2, 548), torch.tensor([.2, .8]),
                        head.prepare_condition(h, valid), valid)
    assert out.shape == (2, 548) and torch.isfinite(out).all()
    assert out[0, 25:].abs().sum() == 0


def test_joint_velocity_head_rejects_low_rank_output_bottleneck():
    with pytest.raises(ValueError, match='low-rank'):
        QueryFlowHead(548, 64, FlowConfig(width=256))
