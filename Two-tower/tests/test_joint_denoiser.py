"""Checks for the single-sequence denoiser (experiments/joint_denoiser_20261216)."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

import train
from casas.joint_denoiser import JointConfig, JointDenoiser
from casas.last_prediction import query_last
from casas.sample_device_normalization import normalize_context
from train_denoiser import (Warmup, WeightAverage, build_model, create_data, evaluate, preflight,
                            train_epoch, validate_config)

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('joint_noise', 'joint_det', 'joint_noise_dlast', 'joint_noise_level')
torch.set_num_threads(1)


def tiny_config(data, arm='joint_noise', pad=False, **joint):
    cfg = train.load_config(ROOT / f'configs/{arm}.yml')
    cfg['dataset'].update(vars(data), pad_context_to_max=pad)
    cfg['query_config'].update(history_window_sec=600, query_span_sec=300, context_max_len=16,
                               query_max_len=8, context_sensors=None, query_sensors=None)
    cfg['model']['device_embedding_mode'] = 'learned'
    cfg['joint'].update(d_model=16, layers=2, heads=2, time_dim=8)
    if cfg['joint']['objective'] == 'flow':
        cfg['joint'].update(sampling_steps=3, num_samples=4, val_sampling_steps=2, val_num_samples=2)
    cfg['joint'].update(joint)
    cfg['window_stride'] = {}
    cfg['train'].update(device='cpu', epochs=1, log_interval=100, warmup_steps=2)
    validate_config(cfg)
    return cfg


def fixture_model(data, perturb=0.0, **kwargs):
    cfg = tiny_config(data, **kwargs)
    dm = create_data(cfg)
    train.set_random_seed(2)
    model = build_model(cfg, dm, torch.device('cpu'))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(perturb * torch.randn_like(p))
    return cfg, dm, model.eval()


def tile(y, rows):
    count = rows // y.shape[0]
    return y[:, None].expand(y.shape[0], count, y.shape[1]).reshape(rows, y.shape[1])


# --------------------------------------------------------------------- configs
def test_arms_differ_in_one_factor_and_keep_the_data_protocol():
    reference = yaml.safe_load((ROOT / 'configs/B_reference.yml').read_text(encoding='utf-8'))
    arms = {arm: train.load_config(ROOT / f'configs/{arm}.yml') for arm in ARMS}
    for arm, cfg in arms.items():
        validate_config(cfg)
        assert cfg['checkpoint']['dir'].endswith('/' + arm)
        assert cfg['query_config'] == reference['query_config']
        changed = {k for k in reference['dataset'] if cfg['dataset'][k] != reference['dataset'][k]}
        assert changed == {'pad_context_to_max'} and cfg['dataset'].keys() == reference['dataset'].keys()
    for arm in ARMS[1:]:
        other, base = deepcopy(arms[arm]), deepcopy(arms['joint_noise'])
        for cfg in (other, base):
            cfg.pop('experiment_note'), cfg['checkpoint'].pop('dir')
        a, b = other.pop('joint'), base.pop('joint')
        assert other == base
        budget = {'sampling_steps', 'num_samples', 'val_sampling_steps', 'val_num_samples'}
        expected = {'joint_det': {'objective'} | budget, 'joint_noise_dlast': {'target_center'},
                    'joint_noise_level': {'level_input'}}[arm]
        assert {k for k in a if a[k] != b[k]} == expected


def test_configs_without_base_load_unchanged():
    path = ROOT / 'configs/R5_last_deterministic.yml'
    assert train.load_config(path) == yaml.safe_load(path.read_text(encoding='utf-8'))


def test_rejects_unknown_keys_and_ambiguous_models(data):
    cfg = tiny_config(data)
    bad = deepcopy(cfg)
    bad['joint']['sigma0'] = 0.5
    with pytest.raises(TypeError):
        validate_config(bad)
    bad = deepcopy(cfg)
    bad['denoiser'] = {}
    with pytest.raises(ValueError, match='exactly one'):
        validate_config(bad)
    bad = deepcopy(cfg)
    bad['window_stride'] = {'test': 2}
    with pytest.raises(ValueError, match='window_stride'):
        validate_config(bad)
    with pytest.raises(ValueError, match='single deterministic pass'):
        JointConfig(objective='regression')


def test_window_stride_thins_train_and_val_only(data):
    cfg = tiny_config(data)
    full = train.create_data_module(cfg)
    full.setup()
    cfg['window_stride'] = {'train': 3, 'val': 2}
    thin = create_data(cfg)
    assert thin.train_dataset.anchor_indices == full.train_dataset.anchor_indices[::3]
    assert thin.val_dataset.anchor_indices == full.val_dataset.anchor_indices[::2]
    assert thin.test_dataset.anchor_indices == full.test_dataset.anchor_indices
    assert len(thin.test_dataset) > 1


# ----------------------------------------------------------------------- model
def test_parameter_count_and_no_parameter_tied_to_length(tmp_path):
    names = [f'house:{i}' for i in range(5)]
    np.savez(tmp_path / 'e.npz', sensor_names=np.array(names),
             embeddings=np.random.randn(5, 1536).astype('float32'))
    model = JointDenoiser(JointConfig(), 5, 'semantic', str(tmp_path / 'e.npz'), names)
    assert sum(p.numel() for p in model.parameters()) == 1_840_129
    level = JointDenoiser(JointConfig(level_input=True), 5, 'semantic', str(tmp_path / 'e.npz'), names)
    assert sum(p.numel() for p in level.parameters()) == 1_840_129 + 2 * 128
    allowed = {1, 2, 4, 64, 128, 256, 384, 512, 768, 1536}
    assert {size for p in model.parameters() for size in p.shape} <= allowed


def test_std_floor_rule_and_unchanged_default():
    values = torch.tensor([[0.3, 1.0, 1.0, 2.0, 2.02, 0.0, 4.0]])[..., None]
    sensor = torch.tensor([[0, 1, 1, 2, 2, 3, 3]])
    batch = {'context_value': values, 'context_sensor': sensor, 'context_mask': torch.zeros(1, 7, dtype=torch.bool)}
    _, old = normalize_context(batch, 5)
    _, new = normalize_context(batch, 5, std_floor=0.1)
    # one reading, constant device, tiny spread, ordinary device, absent device
    torch.testing.assert_close(old.std, torch.tensor([[1.0, 1.0, 0.01, 2.0, 1.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(new.std, torch.tensor([[1.0, 0.1, 0.1, 2.0, 1.0]]), atol=1e-6, rtol=0)
    torch.testing.assert_close(old.mean, new.mean)


def test_untrained_regression_predicts_its_centre(data):
    """Zero-initialised head: the output is the device mean, or Last for target_center=last."""
    for center in ('mean', 'last'):
        _, dm, model = fixture_model(data, arm='joint_det', target_center=center)
        b = next(iter(dm.test_dataloader()))
        pred = model.sample(b)['prediction'].squeeze(-1)
        c = model.encode(b)
        last = query_last(b, model.num_sensors)
        expected = c.mean if center == 'mean' else last.value.squeeze(-1)
        assert last.has_history[c.valid].all()
        torch.testing.assert_close(pred[c.valid], expected[c.valid])


@pytest.mark.parametrize('center', ('mean', 'last'))
def test_level_input_adds_only_the_removed_mean_and_log_std(data, center):
    _, dm, plain = fixture_model(data, target_center=center)
    _, _, level = fixture_model(data, arm='joint_noise_level', target_center=center)
    shared = plain.state_dict()
    assert set(level.state_dict()) - set(shared) == {'level_in.weight'}
    assert all(torch.equal(v, level.state_dict()[k]) for k, v in shared.items())
    b = next(iter(dm.test_dataloader()))
    b['context_sensor'][0, ~b['context_mask'][0]] = b['query_sensor'][0, 0]  # other devices: no history
    b['target_reg'] = torch.full_like(b['target_reg'], 9e9)  # labels must not matter
    a, c = plain.encode(b), level.encode(b)
    v = a.valid
    expected = torch.zeros(*v.shape, 2)
    for i, n in v.nonzero().tolist():
        own = b['context_value'][i, ~b['context_mask'][i] & (b['context_sensor'][i] == b['query_sensor'][i, n]), 0]
        if len(own) >= 2:
            expected[i, n] = torch.stack((own.mean(), own.std(correction=0).clamp_min(0.1).log()))
    assert (expected[v] == 0).all(-1).any() and (expected[v] != 0).all(-1).any()
    added = expected @ level.level_in.weight.T
    torch.testing.assert_close((c.query_tokens - a.query_tokens)[v], added[v], atol=1e-5, rtol=1e-4)
    for x, y in zip(a._replace(query_tokens=a.mean), c._replace(query_tokens=c.mean)):
        torch.testing.assert_close(x, y)  # context tokens, rotary angles, centre and scale are the same


@pytest.mark.parametrize('arm', ('joint_noise', 'joint_noise_dlast', 'joint_noise_level'))
def test_only_the_level_arm_can_tell_a_shifted_window_apart(data, arm):
    _, dm, model = fixture_model(data, perturb=0.2, arm=arm)
    b = next(iter(dm.test_dataloader()))
    _, stats = normalize_context(b, model.num_sensors, std_floor=0.1)
    assert (stats.std.gather(1, b['query_sensor'])[~b['query_mask']] > 0.1).all()
    moved = {**b, 'context_value': 3 * b['context_value'] + 5}
    noise = torch.randn(len(b['query_sensor']), 2, b['query_mask'].shape[1])
    f, g = (model.sample(x, num_samples=2, initial_noise=noise)['prediction'] for x in (b, moved))
    same = torch.allclose(g[~b['query_mask']], (3 * f + 5)[~b['query_mask']], atol=1e-4, rtol=1e-4)
    assert same == (arm != 'joint_noise_level')


@pytest.mark.parametrize('arm', ARMS)
def test_oracle_output_reaches_the_label(data, monkeypatch, arm):
    _, dm, model = fixture_model(data, arm=arm)
    b = next(iter(dm.test_dataloader()))
    c = model.encode(b)
    y = model.normalize_target(b, c)
    if arm == 'joint_det':
        monkeypatch.setattr(model, 'denoise', lambda x, t, cond: tile(y, x.shape[0]))
        out = model.sample(b, c)
    else:
        noise = torch.randn(y.shape[0], 1, y.shape[1])
        monkeypatch.setattr(model, 'denoise', lambda x, t, cond: y - noise[:, 0].masked_fill(~c.valid, 0))
        out = model.sample(b, c, num_samples=1, steps=4, initial_noise=noise)
    torch.testing.assert_close(out['prediction'][c.valid], b['target_reg'][c.valid], atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(out['prediction'][~c.valid]) == 0


@pytest.mark.parametrize('arm', ARMS)
def test_loss_matches_the_formula(data, monkeypatch, arm):
    _, dm, model = fixture_model(data, arm=arm)
    b = next(iter(dm.test_dataloader()))
    c = model.encode(b)
    seen = {}

    def fake(x, t, cond):
        seen.update(x=x, t=t)
        return torch.full_like(x, 0.2)

    monkeypatch.setattr(model, 'denoise', fake)
    noise = torch.randn_like(c.mean)
    t = torch.zeros(len(noise)) if arm == 'joint_det' else torch.linspace(0.1, 0.9, len(noise))
    loss, _ = model.loss(b, c, noise=noise, time=t)
    v = c.valid
    y = (b['target_reg'].squeeze(-1) - c.mean) / c.std
    if arm == 'joint_det':
        target, x = y, torch.zeros_like(y)
    else:
        target, x = y - noise, (1 - t[:, None]) * noise + t[:, None] * y
    torch.testing.assert_close(seen['x'][v], x[v])
    torch.testing.assert_close(loss, ((0.2 - target[v]) * c.std[v]).square().mean())


def test_context_is_clean_and_queries_carry_the_flow_time(data):
    """AdaLN of the context role must not see the query's flow time (all else equal)."""
    _, dm, model = fixture_model(data, perturb=0.1)
    b = next(iter(dm.test_dataloader()))
    c = model.encode(b)
    seen = []
    model.blocks[0].register_forward_pre_hook(lambda m, args: seen.append(args[1:4]))
    x = torch.randn(c.valid.shape)
    model.denoise(x, torch.full((len(x),), 0.1), c)
    model.denoise(x, torch.full((len(x),), 0.7), c)
    torch.testing.assert_close(seen[0][0], seen[1][0])
    torch.testing.assert_close(seen[0][0], model.flow_time(torch.ones(1)))
    assert not torch.allclose(seen[0][1], seen[1][1])
    assert seen[0][2] == b['context_mask'].shape[1]


def test_labels_and_padding_content_are_never_used(data):
    _, dm, model = fixture_model(data, perturb=0.1, pad=True)
    b = next(iter(dm.test_dataloader()))
    assert b['context_mask'].any() and b['query_mask'].any()
    changed = deepcopy(b)
    changed['target_reg'].fill_(float('nan'))
    for prefix in ('context', 'query'):
        mask = changed[prefix + '_mask']
        changed[prefix + '_sensor'][mask] = -1000
        changed[prefix + '_time'][mask] = float('nan')
    changed['context_value'][changed['context_mask']] = float('nan')
    noise = torch.randn(len(b['query_sensor']), 4, 8)
    torch.testing.assert_close(model.sample(b, initial_noise=noise)['samples'],
                               model.sample(changed, initial_noise=noise)['samples'])


def test_padding_length_side_and_context_order_do_not_matter(data):
    _, long, model = fixture_model(data, perturb=0.1, pad=True)
    short = create_data(tiny_config(data, pad=False))
    a, b = next(iter(long.test_dataloader())), next(iter(short.test_dataloader()))
    n = b['query_mask'].shape[1]
    assert a['context_mask'].shape[1] > b['context_mask'].shape[1] and a['query_mask'].shape[1] > n
    noise = torch.randn(len(a['query_sensor']), 2, a['query_mask'].shape[1])
    left = model.sample(a, num_samples=2, initial_noise=noise)['samples'][..., :n]
    right = model.sample(b, num_samples=2, initial_noise=noise[..., :n])['samples']
    torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-4)
    shuffled = dict(b)
    order = torch.randperm(b['context_mask'].shape[1])
    for key in ('context_sensor', 'context_value', 'context_time', 'context_mask'):
        shuffled[key] = b[key][:, order]
    torch.testing.assert_close(right, model.sample(shuffled, num_samples=2, initial_noise=noise[..., :n])['samples'],
                               atol=1e-5, rtol=1e-4)


def test_output_depends_on_elapsed_seconds_not_on_absolute_time(data):
    _, dm, model = fixture_model(data, perturb=0.1)
    b = next(iter(dm.test_dataloader()))
    noise = torch.randn(len(b['query_sensor']), 1, b['query_mask'].shape[1])

    def run(**shift):
        moved = {k: v + shift.get(k, 0) if torch.is_tensor(v) else v for k, v in b.items()}
        return model.sample(moved, num_samples=1, initial_noise=noise)['samples']

    reference = run()
    week = 7 * 86400.0
    torch.testing.assert_close(reference, run(anchor_time=week, context_time=week, query_time=week),
                               atol=1e-5, rtol=1e-4)
    # One week changes neither the day nor the week phase, only the elapsed time.
    assert not torch.allclose(reference, run(query_time=week), atol=1e-4)


def test_queries_read_the_context_until_it_is_hidden(data):
    _, dm, model = fixture_model(data, perturb=0.1)
    b = next(iter(dm.test_dataloader()))
    c = model.encode(b)
    noise = torch.randn(len(b['query_sensor']), 1, b['query_mask'].shape[1])

    def run(condition):
        return model.sample(b, condition, num_samples=1, initial_noise=noise)['samples']

    other = c._replace(context_tokens=c.context_tokens + torch.randn_like(c.context_tokens))
    assert not torch.allclose(run(c), run(other), atol=1e-4)
    torch.testing.assert_close(run(model.without_context(c)), run(model.without_context(other)))


def test_sampling_chunk_size_does_not_change_draws(data):
    _, dm, model = fixture_model(data, perturb=0.1)
    b = next(iter(dm.test_dataloader()))
    noise = torch.randn(len(b['query_sensor']), 5, b['query_mask'].shape[1])
    draws = []
    for size in (2, 5):
        model.cfg = replace(model.cfg, sample_chunk_size=size)
        draws.append(model.sample(b, num_samples=5, initial_noise=noise)['samples'])
    torch.testing.assert_close(*draws, atol=1e-5, rtol=1e-4)


# -------------------------------------------------------------------- training
@pytest.mark.parametrize('arm', ARMS)
def test_every_parameter_is_trained_after_the_zero_initialised_layers_move(data, arm):
    _, dm, model = fixture_model(data, arm=arm)
    result = preflight(model, dm, torch.device('cpu'))
    assert result['gradient_l1']['head.'] > 0
    b = next(iter(dm.train_dataloader()))
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        model.loss(b)[0].backward()
        optimizer.step()
    silent = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    # The regression arm feeds x = 0, so the noise weight cannot receive gradient.
    assert silent == (['noise_in.weight'] if arm == 'joint_det' else [])


def test_warmup_and_weight_average(data):
    _, dm, model = fixture_model(data)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    warmup, average = Warmup(optimizer, 4), WeightAverage(model, 0.5)
    rates = []
    for _ in range(6):
        warmup.step()
        rates.append(optimizer.param_groups[0]['lr'])
    assert rates == pytest.approx([.0025, .005, .0075, .01, .01, .01])
    start = {n: p.detach().clone() for n, p in model.named_parameters()}
    train_epoch(model, dm.train_dataloader(), optimizer, torch.device('cpu'), 1, warmup=None, average=average)
    live = {n: p.detach().clone() for n, p in model.named_parameters()}
    with average.applied(model):
        inside = model.head.weight.detach().clone()
        torch.testing.assert_close(inside, average.shadow['head.weight'])
    torch.testing.assert_close(model.head.weight.detach(), live['head.weight'], rtol=0, atol=0)
    assert not torch.allclose(inside, live['head.weight'])
    assert not torch.allclose(inside, start['head.weight'])


def test_context_hidden_evaluation_reports_the_same_queries(data):
    _, dm, model = fixture_model(data, perturb=0.1)
    a = evaluate(model, dm.test_dataloader(), dm, torch.device('cpu'), 3)
    z = evaluate(model, dm.test_dataloader(), dm, torch.device('cpu'), 3, context_zero=True)
    for group in a['groups']:
        assert a['groups'][group]['n'] == z['groups'][group]['n']
        assert a['groups'][group]['last_nrmse'] == z['groups'][group]['last_nrmse']
    assert a['groups']['all']['nrmse'] != z['groups']['all']['nrmse']


@pytest.mark.parametrize('arm', ('joint_noise', 'joint_det'))
def test_cli_one_epoch_checkpoint_reload_and_export(data, tmp_path, arm):
    cfg = tiny_config(data, arm=arm)
    cfg['checkpoint']['dir'] = str(tmp_path / 'output')
    cfg_path = tmp_path / 'tiny.yml'
    cfg_path.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    command = [sys.executable, str(ROOT / 'src/train_denoiser.py'), '--config', str(cfg_path)]
    run = subprocess.run(command + ['--train'], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    summary = json.loads((tmp_path / 'output/training_summary.json').read_text())
    assert summary['status'] == 'completed' and summary['actual_epochs'] == 1
    # val_batch_stride thins the per-epoch selection only; the exports score every batch.
    selection = json.loads((tmp_path / 'output/training_history.json').read_text())['epochs'][0]['val']
    exported = summary['exports']['val']
    assert selection['batch_stride'] == cfg['joint']['val_batch_stride'] == 3
    assert exported['batch_stride'] == summary['exports']['test']['batch_stride'] == 1
    assert 0 < selection['groups']['all']['n'] < exported['groups']['all']['n']
    saved = json.loads((tmp_path / 'output/config.json').read_text(encoding='utf-8'))
    assert set(saved['model']) == {'device_embedding_mode', 'semantic_device_embedding_path',
                                   'num_sensors', 'semantic_device_names'}
    run = subprocess.run(command + ['--evaluate', str(tmp_path / 'output/checkpoints/best_model.pt'),
                                    '--output', str(tmp_path / 'reloaded')], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    reloaded = json.loads((tmp_path / 'reloaded/test_metrics.json').read_text())
    assert reloaded['groups'] == summary['exports']['test']['groups']
