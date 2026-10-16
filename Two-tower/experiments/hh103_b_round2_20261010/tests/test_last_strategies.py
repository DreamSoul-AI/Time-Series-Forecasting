from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
import yaml
import pytest
from casas.dataset import CasasDataset, QueryConfig
from casas.sample_device_normalization import normalize_context, restore_queries
from casas.last_prediction import apply_last_strategy, forecast_loss, query_last
from casas.losses import MultiTaskLoss, LossConfig
from train import create_model, create_data_module, set_random_seed
R=Path(__file__).resolve().parents[1]


def test_raw_label_threshold_equality_ties_padding_missing():
    d=object.__new__(CasasDataset)
    d.cfg=QueryConfig(emit_last_change_targets=True,change_threshold_train_sigma=.25)
    d.value_stats_by_sensor={'A':(100,8.),'B':(10,1.)}
    d.sensor_vocab={'A':0,'B':1}
    d.sensor_indices=np.array([0,0,0,0,0,1])
    d.timestamps=np.array([1.,2.,2.,3.,3.,3.])
    d.raw_values=np.array([[100.],[102.],[104.],[106.],[106.001],[10.]])
    d.values=d.raw_values*999 # MUST NOT influence raw labels
    out=d._build_last_change_targets(np.array([0,1,2,-1]),np.array([3,4,5,-1]))
    assert out['target_change'][:,0].tolist()==[0.,1.,0.,0.]
    assert out['mask_change'].tolist()==[True,True,False,False]


def batch():
    return dict(context_value=torch.tensor([[[2.],[6.],[100.],[100.]]]),
                context_sensor=torch.tensor([[0,0,1,1]]),context_time=torch.tensor([[1.,2.,1.,2.]]),
                context_mask=torch.zeros(1,4,dtype=torch.bool),query_sensor=torch.tensor([[0,1,2,-1]]),
                query_mask=torch.tensor([[False,False,False,True]]))


def test_residual_zero_means_last_and_never_adds_mean():
    b=batch(); _,stats=normalize_context(b,3)
    raw=torch.zeros(1,4,1,requires_grad=True)
    o=apply_last_strategy({'prediction':raw},b,stats,3,'last_residual')
    torch.testing.assert_close(o['prediction'].flatten(),torch.tensor([6.,100.,0.,0.]))
    o['prediction'].sum().backward()
    torch.testing.assert_close(raw.grad.flatten(),torch.tensor([2.,1.,1.,0.]))
    o=apply_last_strategy({'prediction':torch.ones_like(raw)},b,stats,3,'last_residual')
    torch.testing.assert_close(o['prediction'].flatten(),torch.tensor([8.,101.,1.,0.]))


def test_gate_and_all_query_regression_gradient_and_mask():
    b=batch();_,stats=normalize_context(b,3)
    b.update(target_reg=torch.tensor([[[9.],[101.],[4.],[999.]]]),mask_reg=~b['query_mask'],
             target_change=torch.tensor([[[1.],[0.],[1.],[1.]]]),mask_change=torch.tensor([[True,True,False,False]]))
    raw=torch.zeros(1,4,1,requires_grad=True)
    logits=torch.tensor([[[-4.],[4.],[-4.],[-4.]]],requires_grad=True)
    o=apply_last_strategy({'prediction':raw,'change_logits':logits},b,stats,3,'classification_gate')
    torch.testing.assert_close(o['prediction'].flatten(),torch.tensor([6.,100.,0.,0.]))
    criterion=MultiTaskLoss(LossConfig(binary_weight=1,regression_type='mse'))
    loss,parts=forecast_loss(o,b,criterion)
    expected=((torch.tensor([4.,100.,0.])-torch.tensor([9.,101.,4.]))**2).mean()
    torch.testing.assert_close(parts[3],expected)
    torch.testing.assert_close(loss,parts[3]+parts[0])
    loss.backward()
    assert raw.grad[0,0,0]!=0 # head trains even when gate selects last
    assert raw.grad[0,2,0]!=0 # no history still trains regression
    assert logits.grad[0,2,0]==0 and logits.grad[0,3,0]==0
    assert logits.grad[0,0,0]!=0 and logits.grad[0,1,0]!=0
    assert raw.grad[0,3,0]==0


@pytest.mark.parametrize('arm',['classification_gate','last_residual'])
def test_full_model_preserves_B_initialization_no_future_leak_and_backward(data,arm):
    cfg=yaml.safe_load((R/'configs'/f'{arm}.yml').read_text())
    cfg['dataset'].update(vars(data))
    cfg['query_config'].update(history_window_sec=180,query_span_sec=180,context_max_len=16,
                              query_max_len=8,context_sensors=None,query_sensors=None)
    dm=create_data_module(cfg);dm.setup()
    cfg['model'].update(context_max_len=16,pred_len=8,timemixer_pred_len=8,d_model=8,
                        query_mlp_hidden=8,num_sensors=len(dm.sensor_vocab),device_embedding_mode='learned')
    set_random_seed(2);m=create_model(cfg,torch.device('cpu'));rng=torch.get_rng_state()
    bcfg=deepcopy(cfg);bcfg['model']['last_strategy']='none'
    set_random_seed(2);base=create_model(bcfg,torch.device('cpu'))
    assert torch.equal(rng,torch.get_rng_state())
    for k,v in base.state_dict().items():torch.testing.assert_close(m.state_dict()[k],v,rtol=0,atol=0)
    m.eval();base.eval()
    b=next(iter(dm.test_dataloader()))
    o=m(b);altered=dict(b,target_reg=b['target_reg']+1e8,target_change=1-b['target_change'])
    torch.testing.assert_close(o['prediction'],m(altered)['prediction'])
    last=query_last(b,len(dm.sensor_vocab))
    assert torch.equal(b['mask_change'],b['mask_reg'] & last.has_history)
    normed,stats=normalize_context(b,len(dm.sensor_vocab))
    if arm=='classification_gate':torch.testing.assert_close(o['regression_prediction'],base(b)['prediction'])
    else:
        std=stats.std.gather(1,b['query_sensor']).unsqueeze(-1)
        target_residual=(b['target_reg']-last.value)/std
        core=m._forward_core(normed)['prediction']
        mask=b['mask_reg']
        torch.testing.assert_close((o['prediction']-b['target_reg'])[mask],((core-target_residual)*std)[mask])
    criterion=MultiTaskLoss(LossConfig(binary_weight=cfg['loss']['binary_weight'],regression_type='mse'))
    loss,parts=forecast_loss(o,b,criterion);loss.backward()
    grads=[p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    if arm=='classification_gate':assert sum(p.grad.abs().sum() for p in m.change_head.parameters() if p.grad is not None)>0
    assert all(not n.enabled for n in m.context_tower.timemixer_backbone.timemixer.normalize_layers)
