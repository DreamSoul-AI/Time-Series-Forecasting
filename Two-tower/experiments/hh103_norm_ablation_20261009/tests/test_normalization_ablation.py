from copy import deepcopy
from pathlib import Path
import sys
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from casas.sample_device_normalization import normalize_context, restore_queries
from model.timemixer import Normalize
from train import create_model, create_data_module


def batch():
    return {
        'context_value': torch.tensor([[[2.], [10.], [6.], [10.], [9.], [999.]],
                                       [[20.], [2.], [28.], [6.], [3.], [-999.]]]),
        'context_sensor': torch.tensor([[0,1,0,1,2,-1], [0,1,0,1,2,-1]]),
        'context_mask': torch.tensor([[0,0,0,0,0,1], [0,0,0,0,0,1]], dtype=torch.bool),
        'query_sensor': torch.tensor([[0,1,2,3,-1], [0,1,2,3,-1]]),
        'query_mask': torch.tensor([[0,0,0,0,1], [0,0,0,0,1]], dtype=torch.bool),
        'target_reg': torch.randn(2,5,1),
    }


def test_device_sample_separation_and_population_stats():
    b = batch(); normalized, stats = normalize_context(b, 4)
    torch.testing.assert_close(stats.mean, torch.tensor([[4.,10.,0.,0.], [24.,4.,0.,0.]]))
    torch.testing.assert_close(stats.std, torch.tensor([[2.,1.,1.,1.], [4.,2.,1.,1.]]))
    torch.testing.assert_close(normalized['context_value'][0,:,0], torch.tensor([-1.,0.,1.,0.,9.,0.]))
    torch.testing.assert_close(normalized['context_value'][1,:,0], torch.tensor([-1.,-1.,1.,1.,3.,0.]))
    assert stats.count.tolist() == [[2.,2.,1.,0.], [2.,2.,1.,0.]]
    assert normalized['target_reg'] is b['target_reg']
    assert b['context_value'][0,0,0] == 2  # no in-place batch mutation
    assert not stats.mean.requires_grad and not stats.std.requires_grad


def test_history_roundtrip_and_query_specific_inverse_gradient():
    b = batch(); normalized, stats = normalize_context(b, 4)
    history_queries = dict(b, query_sensor=b['context_sensor'], query_mask=b['context_mask'])
    restored = restore_queries(normalized['context_value'], history_queries, stats)
    torch.testing.assert_close(restored[~b['context_mask']], b['context_value'][~b['context_mask']])
    pred = torch.ones(2,5,1, requires_grad=True)
    restored = restore_queries(pred, b, stats)
    torch.testing.assert_close(restored[:,:,0], torch.tensor([[6.,11.,1.,1.,0.], [28.,6.,1.,1.,0.]]))
    restored.sum().backward()
    torch.testing.assert_close(pred.grad[:,:,0], torch.tensor([[2.,1.,1.,1.,0.], [4.,2.,1.,1.,0.]]))


def test_no_future_or_padding_leakage():
    b = batch(); a, sa = normalize_context(b, 4)
    altered = deepcopy(b)
    altered['target_reg'].fill_(1e8)
    altered['context_value'][altered['context_mask']] = float('nan')
    altered['query_sensor'][:,0] = 3
    c, sc = normalize_context(altered, 4)
    torch.testing.assert_close(a['context_value'], c['context_value'])
    for x, y in zip(sa, sc): torch.testing.assert_close(x, y)


def test_other_sample_cannot_change_statistics():
    b = batch(); a, sa = normalize_context(b, 4)
    b['context_value'][1] *= 1000
    c, sc = normalize_context(b, 4)
    torch.testing.assert_close(a['context_value'][0], c['context_value'][0])
    for x,y in zip(sa,sc): torch.testing.assert_close(x[0],y[0])


def test_all_padding_and_tiny_positive_variance():
    b = batch(); b['context_mask'][0] = True
    b['context_value'][1,0,0] = 1.
    b['context_value'][1,2,0] = 1.0000002
    out, stats = normalize_context(b, 4)
    assert torch.isfinite(out['context_value']).all()
    torch.testing.assert_close(stats.mean[0], torch.zeros(4))
    torch.testing.assert_close(stats.std[0], torch.ones(4))
    assert stats.std[1,0] == pytest.approx(1e-5)


@pytest.mark.parametrize('mode', ['norm','denorm'])
def test_internal_disabled_is_identity_even_for_nonidentity_affine(mode):
    norm = Normalize(1, denorm_mode='inverse_affine')
    norm.enabled = False
    with torch.no_grad(): norm.weight.fill_(-2); norm.bias.fill_(17)
    x = torch.randn(2,8,1, requires_grad=True)
    y = norm(x, mode)
    assert y is x
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    assert norm.weight.grad is None and norm.bias.grad is None


def test_default_internal_behavior_remains_enabled():
    norm = Normalize(1, denorm_mode='inverse_affine')
    x = torch.tensor([[[2.],[6.]]])
    z = norm(x, 'norm')
    assert not torch.allclose(x,z)
    torch.testing.assert_close(norm(z,'denorm'),x)


@pytest.mark.parametrize('arm', ['no_internal', 'sample_device'])
def test_actual_mahv_model_and_output_units(data, arm):
    cfg = yaml.safe_load((ROOT/'configs'/f'{arm}.yml').read_text())
    cfg['dataset'].update(vars(data))
    cfg['query_config'].update(history_window_sec=180, query_span_sec=180,
                              context_max_len=16, query_max_len=8,
                              context_sensors=None, query_sensors=None)
    dm = create_data_module(cfg); dm.setup()
    cfg['model'].update(context_max_len=16, pred_len=8, timemixer_pred_len=8,
                        d_model=8, query_mlp_hidden=8, num_sensors=len(dm.sensor_vocab),
                        device_embedding_mode='learned', timemixer_share_device_embedding=True)
    model = create_model(cfg, torch.device('cpu')); model.eval()
    norms = model.context_tower.timemixer_backbone.timemixer.normalize_layers
    assert all(not n.enabled for n in norms)
    assert all(not p.requires_grad for n in norms for p in n.parameters())
    calls=[]
    def check(n, args, out):
        assert out is args[0]
        calls.append(args[1])
    handles=[n.register_forward_hook(check) for n in norms]
    b=next(iter(dm.test_dataloader()))
    prediction=model(b)['prediction']
    assert 'norm' in calls and 'denorm' in calls
    if arm == 'sample_device':
        normalized, stats = normalize_context(b,len(dm.sensor_vocab))
        expected=restore_queries(model._forward_core(normalized)['prediction'],b,stats)
    else:
        expected=model._forward_core(b)['prediction']
    torch.testing.assert_close(prediction,expected)
    altered=dict(b, target_reg=b['target_reg']+1e6)
    torch.testing.assert_close(model(altered)['prediction'],prediction)
    assert prediction.shape == b['target_reg'].shape
    assert torch.isfinite(prediction).all()
    ((prediction-b['target_reg'])[b['mask_reg']].square().mean()).backward()
    active=[p.grad for p in model.parameters() if p.grad is not None]
    assert active and all(torch.isfinite(g).all() for g in active)
    for h in handles: h.remove()
