from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

import train
from casas.last_prediction import query_last
from casas.query_denoiser import DenoiserConfig, QueryTowerDenoiser, expand_condition
from train_denoiser import build_model, evaluate, preflight, train_epoch, validate_config

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


def tiny_config(data, **denoiser):
    cfg = yaml.safe_load((ROOT / 'configs/R2_last_x1.yml').read_text())
    cfg['dataset'].update(vars(data))
    cfg['query_config'].update(history_window_sec=180, query_span_sec=180,
                              context_max_len=16, query_max_len=8,
                              context_sensors=None, query_sensors=None)
    cfg['model'].update(context_max_len=16, pred_len=8, timemixer_pred_len=8,
                        d_model=8, query_mlp_hidden=8, device_embedding_mode='learned')
    cfg['denoiser'].update(num_samples=4, sampling_steps=3, sample_chunk_size=2, time_dim=8,
                           val_num_samples=2, val_sampling_steps=2, loss_space='sample_device')
    cfg['denoiser'].update(denoiser)
    cfg['train'].update(device='cpu', epochs=1, log_interval=100)
    validate_config(cfg)
    return cfg


def fixture_model(data, **denoiser):
    cfg = tiny_config(data, **denoiser)
    dm = train.create_data_module(cfg)
    dm.setup()
    train.set_random_seed(2)
    model = build_model(cfg, dm, torch.device('cpu'))
    return cfg, dm, model


def test_configs_change_only_authorized_axes():
    baseline = yaml.safe_load((ROOT / 'configs/B_reference.yml').read_text())
    for path in sorted((ROOT / 'configs').glob('R[1-5]_*.yml')):
        cfg = yaml.safe_load(path.read_text())
        validate_config(cfg)
        restored = deepcopy(cfg)
        restored.pop('denoiser')
        restored['experiment_note'] = baseline.get('experiment_note')
        restored['checkpoint']['dir'] = baseline['checkpoint']['dir']
        restored['model'].pop('last_strategy', None)
        assert restored == baseline, path.name


@pytest.mark.parametrize('x0_mode', ['noise_query', 'noise_mid', 'last'])
def test_x1_oracle_reaches_target_for_every_start(data, monkeypatch, x0_mode):
    cfg, dm, model = fixture_model(data, x0_mode=x0_mode, param='x1')
    model.eval()
    b = next(iter(dm.test_dataloader()))
    c = model.encode(b)
    y = model.normalize_target(b, c)
    monkeypatch.setattr(model, 'denoise', lambda x, t, cond: _tile(y, x.shape[0]))
    out = model.sample(b, c, num_samples=3, steps=5)
    torch.testing.assert_close(out['prediction'][c.valid], b['target_reg'][c.valid], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out['prediction_median'][c.valid], b['target_reg'][c.valid], atol=1e-5, rtol=1e-5)
    assert torch.count_nonzero(out['prediction'][~c.valid]) == 0


def _tile(y, rows):
    count = rows // y.shape[0]
    return y[:, None, :].expand(y.shape[0], count, y.shape[1]).reshape(rows, y.shape[1])


def test_velocity_oracle_and_last_start_with_zero_sigma(data, monkeypatch):
    cfg, dm, model = fixture_model(data, x0_mode='last', param='velocity', sigma0=0.0)
    model.eval()
    b = next(iter(dm.test_dataloader()))
    c = model.encode(b)
    y = model.normalize_target(b, c)
    # Zero velocity + sigma0=0 must return exactly the Last baseline in fixed train-z.
    monkeypatch.setattr(model, 'denoise', lambda x, t, cond: torch.zeros_like(x))
    out = model.sample(b, c, num_samples=2, steps=4)
    last = query_last(b, model.backbone.cfg.num_sensors)
    torch.testing.assert_close(out['prediction'][c.valid], last.value[c.valid], atol=1e-5, rtol=1e-5)
    # Oracle velocity y - x0 reaches the label.
    monkeypatch.setattr(model, 'denoise', lambda x, t, cond: _tile(y - c.last, x.shape[0]))
    out = model.sample(b, c, num_samples=2, steps=4)
    torch.testing.assert_close(out['prediction'][c.valid], b['target_reg'][c.valid], atol=1e-5, rtol=1e-5)


def test_loss_targets_and_loss_space(data, monkeypatch):
    for param in ('velocity', 'x1'):
        for space in ('sample_device', 'fixed_train_z'):
            cfg, dm, model = fixture_model(data, x0_mode='last', param=param, loss_space=space)
            b = next(iter(dm.test_dataloader()))
            c = model.encode(b)
            y = model.normalize_target(b, c)
            monkeypatch.setattr(model, 'denoise', lambda x, t, cond: torch.zeros_like(x))
            noise = torch.ones_like(y) * .37
            t = torch.full((y.shape[0],), .6)
            loss, detail = model.loss(b, c, noise=noise, time=t)
            x0 = (c.last + .5 * noise).masked_fill(~c.valid, 0)
            target = (y - x0) if param == 'velocity' else y
            err = target[c.valid]
            if space == 'fixed_train_z':
                err = err * c.std[c.valid]
            torch.testing.assert_close(loss, err.square().mean())
            assert detail['valid_queries'] == int(c.valid.sum())


def test_encoder_never_uses_labels_or_padding(data):
    cfg, dm, model = fixture_model(data, x0_mode='last')
    model.eval()
    with torch.no_grad():
        model.backbone.metadata_hyper_linear.weight.normal_(std=.01)
        model.direct_head.weight.normal_(std=.01)
    b = next(iter(dm.test_dataloader()))
    c = model.encode(b)
    changed = deepcopy(b)
    changed['target_reg'].fill_(float('nan'))
    changed['mask_reg'].logical_not_()
    for prefix in ('context', 'query'):
        mask = changed[prefix + '_mask']
        changed[prefix + '_sensor'][mask] = -1000
        changed[prefix + '_time'][mask] = float('nan')
    changed['context_value'][changed['context_mask']] = float('nan')
    other = model.encode(changed)
    for left, right in zip(c, other):
        if left is None:
            assert right is None
        else:
            torch.testing.assert_close(left, right)
    noise = torch.randn(b['query_sensor'].shape[0], 4, 8)
    a = model.sample(b, initial_noise=noise)
    z = model.sample(changed, initial_noise=noise)
    torch.testing.assert_close(a['samples'], z['samples'])


def test_noise_mid_ignores_query_identity_at_init(data):
    cfg, dm, model = fixture_model(data, x0_mode='noise_mid', history_flag_embedding=False)
    model.eval()
    with torch.no_grad():
        # Zero-initialised readouts make the output constant; open the direct head
        # so that the query state actually reaches the output in this check.
        model.direct_head.weight.normal_(std=.5)
    b = next(iter(dm.test_dataloader()))
    c = model.encode(b)
    permuted = c._replace(query_emb=torch.randn_like(c.query_emb))
    noise = torch.randn(b['query_sensor'].shape[0], 2, 8)
    a = model.sample(b, c, num_samples=2, initial_noise=noise)['samples']
    z = model.sample(b, permuted, num_samples=2, initial_noise=noise)['samples']
    torch.testing.assert_close(a, z)
    with torch.no_grad():
        model.mid_gates.fill_(1.0)
    w = model.sample(b, permuted, num_samples=2, initial_noise=noise)['samples']
    assert not torch.allclose(a, w)


def test_sampling_chunk_size_does_not_change_draws(data):
    _, dm, model = fixture_model(data)
    b = next(iter(dm.test_dataloader()))
    model.eval()
    with torch.no_grad():
        model.direct_head.weight.normal_(std=.1)
    c = model.encode(b)
    noise = torch.randn(c.valid.shape[0], 5, 8)
    a = model.sample(b, c, num_samples=5, initial_noise=noise)['samples']
    model.cfg = replace(model.cfg, sample_chunk_size=5)
    z = model.sample(b, c, num_samples=5, initial_noise=noise)['samples']
    torch.testing.assert_close(a, z)


def test_intermediate_snapshots_and_context_zero(data):
    _, dm, model = fixture_model(data, sampling_steps=10, intermediate_t=[0.5, 0.8])
    b = next(iter(dm.test_dataloader()))
    model.eval()
    c = model.encode(b)
    out = model.sample(b, c, num_samples=2)
    assert set(out['intermediate']) == {'0.50', '0.80'}
    assert out['intermediate']['0.50'].shape == out['prediction'].shape
    res = evaluate(model, dm.test_dataloader(), dm, torch.device('cpu'), 3, context_zero=True)
    assert res['context_zero'] and 't=0.50' in res['pooled_nrmse_by_aggregate']
    assert res['groups']['all']['n'] > 0
    strided = evaluate(model, dm.test_dataloader(), dm, torch.device('cpu'), 3, batch_stride=2)
    assert 0 < strided['groups']['all']['n'] < res['groups']['all']['n'] or len(dm.test_dataloader()) == 1


def test_backbone_gradients_after_first_step(data):
    cfg, dm, model = fixture_model(data)
    result = preflight(model, dm, torch.device('cpu'))
    assert result['gradient_l1']['direct_head.'] > 0
    assert result['gradient_l1']['backbone.metadata_'] > 0
    b = next(iter(dm.train_dataloader()))
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss, _ = model.loss(b)
    loss.backward()
    optimizer.step()
    model.zero_grad(set_to_none=True)
    loss, _ = model.loss(b)
    loss.backward()
    for prefix in ('backbone.context_tower.', 'backbone.query_tower.', 'backbone.metadata_',
                   'value_proj.', 'time_mlp.'):
        assert sum(float(p.grad.abs().sum()) for n, p in model.named_parameters()
                   if n.startswith(prefix) and p.grad is not None) > 0, prefix
    norms = model.backbone.context_tower.timemixer_backbone.timemixer.normalize_layers
    assert all(not n.enabled for n in norms)


def test_train_time_zero_is_deterministic_control(data):
    cfg, dm, model = fixture_model(data, x0_mode='last', param='x1', sigma0=0.0,
                                   train_time_mode='zero', num_samples=1, sampling_steps=1)
    b = next(iter(dm.train_dataloader()))
    c = model.encode(b)
    loss, _ = model.loss(b, c)
    assert torch.isfinite(loss)
    model.eval()
    a = model.sample(b, c)
    z = model.sample(b, c, initial_noise=torch.randn(c.valid.shape[0], 1, 8) * 5)
    torch.testing.assert_close(a['prediction'], z['prediction'])


@pytest.mark.parametrize('x0_mode,param', [('last', 'x1'), ('noise_mid', 'velocity')])
def test_cli_one_epoch_checkpoint_reload_and_export(data, tmp_path, x0_mode, param):
    cfg = tiny_config(data, x0_mode=x0_mode, param=param)
    cfg['checkpoint']['dir'] = str(tmp_path / 'output')
    cfg_path = tmp_path / 'tiny.yml'
    cfg_path.write_text(yaml.safe_dump(cfg))
    command = [sys.executable, str(ROOT / 'src/train_denoiser.py'), '--config', str(cfg_path)]
    run = subprocess.run(command + ['--train'], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    summary = json.loads((tmp_path / 'output/training_summary.json').read_text())
    assert summary['status'] == 'completed' and summary['actual_epochs'] == 1
    assert summary['exports']['test_context_zero']['context_zero']
    checkpoint = tmp_path / 'output/checkpoints/best_model.pt'
    run = subprocess.run(command + ['--evaluate', str(checkpoint), '--output', str(tmp_path / 'reloaded')],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    reloaded = json.loads((tmp_path / 'reloaded/test_metrics.json').read_text())
    assert reloaded['groups'] == summary['exports']['test']['groups']
    run = subprocess.run(command + ['--train'], capture_output=True, text=True)
    assert run.returncode != 0 and 'FileExistsError' in run.stderr


def test_rejects_old_flow_section_and_bad_denoiser_values(data):
    cfg = tiny_config(data)
    bad = deepcopy(cfg)
    bad['flow'] = {}
    with pytest.raises(ValueError, match='flow'):
        validate_config(bad)
    with pytest.raises(ValueError):
        DenoiserConfig(x0_mode='gaussian')
    with pytest.raises(ValueError):
        DenoiserConfig(x0_mode='noise_query', sigma0=0.1)
