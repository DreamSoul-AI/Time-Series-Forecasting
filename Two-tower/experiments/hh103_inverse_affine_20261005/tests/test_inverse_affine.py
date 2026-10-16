from copy import deepcopy
from pathlib import Path
import sys
import pytest
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from model.timemixer import Normalize
from train import create_model, create_data_module
from test_train_period_calibration import data


@pytest.mark.parametrize('weight',[0.7,-0.4,2.0])
@pytest.mark.parametrize('masked',[False,True])
def test_roundtrip_nonidentity_affine_and_padding(weight,masked):
    x=torch.tensor([[[900.],[2.],[5.],[11.]], [[-800.],[-3.],[7.],[13.]]],dtype=torch.float64)
    valid=torch.tensor([[[0.],[1.],[1.],[1.]],[[0.],[1.],[1.],[1.]]]) if masked else None
    m=Normalize(1,denorm_mode='inverse_affine').double()
    with torch.no_grad():m.weight.fill_(weight);m.bias.fill_(0.35)
    y=m(x,'norm',valid_mask=valid)
    restored=m(y,'denorm')
    keep=valid.bool() if masked else torch.ones_like(x,dtype=torch.bool)
    torch.testing.assert_close(restored[keep],x[keep],rtol=1e-10,atol=1e-10)
    if masked:torch.testing.assert_close(m.mean,x[:,1:].mean(dim=1,keepdim=True))
    # Forecast horizon need not match history length.
    future=torch.tensor([[[3.],[6.]],[[1.],[4.]]],dtype=torch.float64)
    z=(future-m.mean)/m.std*m.weight+m.bias
    torch.testing.assert_close(m(z,'denorm'),future,rtol=1e-10,atol=1e-10)


@pytest.mark.parametrize('weight',[0.0,1e-12,-1e-12,1e-5,-1e-5])
def test_small_affine_weight_has_finite_forward_and_backward(weight):
    m=Normalize(1,denorm_mode='inverse_affine')
    with torch.no_grad():m.weight.fill_(weight);m.bias.fill_(0.2)
    m(torch.tensor([[[1.],[3.],[5.]]]),'norm')
    candidate=torch.tensor([[[0.8],[1.2]]],requires_grad=True)
    restored=m(candidate,'denorm')
    assert torch.isfinite(restored).all()
    restored.square().mean().backward()
    for gradient in [candidate.grad,m.weight.grad,m.bias.grad]:
        assert gradient is not None and torch.isfinite(gradient).all()
    if weight<0:assert (restored<m.mean).all()


@pytest.mark.parametrize('affine,non_norm',[(False,False),(True,True)])
def test_no_affine_path_remains_invertible(affine,non_norm):
    m=Normalize(1,affine=affine,non_norm=non_norm,denorm_mode='inverse_affine')
    x=torch.tensor([[[2.],[2.],[2.]]])
    torch.testing.assert_close(m(m(x,'norm'),'denorm'),x)


def test_legacy_behavior_is_preserved():
    m=Normalize(1,denorm_mode='legacy')
    with torch.no_grad():m.weight.fill_(0.7);m.bias.fill_(0.3)
    m(torch.tensor([[[1.],[2.],[5.]]]),'norm')
    z=torch.tensor([[[0.1],[0.2]]])
    torch.testing.assert_close(m(z,'denorm'),(z*m.std+m.mean)*m.weight+m.bias)


def test_actual_mahv_readout_uses_corrected_scale_zero_denorm(data):
    cfg=yaml.safe_load((ROOT/'configs/loo_hh103_inverse_affine.yml').read_text())
    cfg=deepcopy(cfg);cfg['dataset'].update(vars(data))
    cfg['query_config'].update(history_window_sec=180,query_span_sec=180,
        context_max_len=16,query_max_len=8,context_sensors=None,query_sensors=None)
    dm=create_data_module(cfg);dm.setup()
    cfg['model'].update(context_max_len=16,pred_len=8,timemixer_pred_len=8,
        d_model=8,query_mlp_hidden=8,moving_avg=3,num_sensors=len(dm.sensor_vocab),
        device_embedding_mode='learned',timemixer_share_device_embedding=True)
    model=create_model(cfg,torch.device('cpu'));model.eval()
    norms=model.context_tower.timemixer_backbone.timemixer.normalize_layers
    assert all(m.denorm_mode=='inverse_affine' for m in norms)
    calls=[]
    def check(m,args,out):
        if len(args)>1 and args[1]=='denorm':
            expected=((args[0]-m.bias)/m.weight)*m.std+m.mean
            torch.testing.assert_close(out,expected)
            calls.append(id(m))
    handles=[]
    for m in norms:
        with torch.no_grad():m.weight.fill_(0.7);m.bias.fill_(0.2)
        handles.append(m.register_forward_hook(check))
    batch=next(iter(dm.test_dataloader()))
    pred=model(batch)['prediction']
    assert id(norms[0]) in calls
    assert pred.shape==batch['target_reg'].shape and torch.isfinite(pred).all()
    (pred[batch['mask_reg']]-batch['target_reg'][batch['mask_reg']]).square().mean().backward()
    assert norms[0].weight.grad is not None and torch.isfinite(norms[0].weight.grad).all()
    for h in handles:h.remove()
