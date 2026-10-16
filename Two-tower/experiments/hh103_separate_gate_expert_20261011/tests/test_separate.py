from pathlib import Path
from copy import deepcopy
import csv,gzip
import numpy as np
import torch,yaml,pytest
from casas.dataset import CasasDataset,QueryConfig
from casas.separate_objectives import objective,Metrics
from train import create_model,create_data_module,set_random_seed
from train_separate import run_epoch,export_split
R=Path(__file__).resolve().parents[1]
torch.set_num_threads(1)

def test_raw_threshold_boundary_missing_and_ties():
    d=object.__new__(CasasDataset)
    d.cfg=QueryConfig(emit_last_change_targets=True,change_threshold_train_sigma=.5)
    d.value_stats_by_sensor={'A':(100,8.),'B':(10,1.)}
    d.sensor_vocab={'A':0,'B':1}
    d.sensor_indices=np.array([0,0,0,0,0,1]);d.timestamps=np.array([1.,2.,2.,3.,3.,3.])
    d.raw_values=np.array([[100.],[102.],[104.],[108.],[108.001],[10.]])
    d.values=d.raw_values*999
    out=d._build_last_change_targets(np.array([0,1,2,-1]),np.array([3,4,5,-1]))
    assert out['target_change'][:,0].tolist()==[0.,1.,0.,0.]
    assert out['mask_change'].tolist()==[True,True,False,False]

def test_objective_gradient_masks_and_no_regression_graph():
    b=dict(mask_reg=torch.tensor([[True,True,True,False]]),mask_change=torch.tensor([[True,True,False,False]]),
           target_change=torch.tensor([[[1.],[0.],[1.],[1.]]]),target_reg=torch.ones(1,4,1))
    pred=torch.zeros(1,4,1,requires_grad=True);logits=torch.zeros_like(pred,requires_grad=True)
    o={'prediction':pred,'change_logits':logits}
    loss,mask=objective(o,b,'gate_only');loss.backward()
    assert pred.grad is None
    assert logits.grad[0,:2].abs().sum()>0 and logits.grad[0,2:].abs().sum()==0
    logits.grad=None
    loss,mask=objective(o,b,'change_only');loss.backward()
    assert mask.tolist()==[[True,False,False,False]]
    assert pred.grad.flatten().tolist()==[-2.,0.,0.,0.] and logits.grad is None

def fixture_model(data,task):
    cfg=yaml.safe_load((R/'configs'/f'{task}.yml').read_text())
    cfg['dataset'].update(vars(data))
    cfg['query_config'].update(history_window_sec=180,query_span_sec=180,context_max_len=16,query_max_len=8,context_sensors=None,query_sensors=None)
    dm=create_data_module(cfg);dm.setup()
    cfg['model'].update(context_max_len=16,pred_len=8,timemixer_pred_len=8,d_model=8,query_mlp_hidden=8,num_sensors=len(dm.sensor_vocab),device_embedding_mode='learned')
    set_random_seed(2);model=create_model(cfg,torch.device('cpu'))
    return cfg,dm,model

@pytest.mark.parametrize('task',['gate_only','change_only'])
def test_actual_model_gradient_init_no_leak_and_export(data,tmp_path,task):
    cfg,dm,m=fixture_model(data,task);rng=torch.get_rng_state()
    bcfg=deepcopy(cfg);bcfg['model']['last_strategy']='none'
    set_random_seed(2);base=create_model(bcfg,torch.device('cpu'))
    assert torch.equal(rng,torch.get_rng_state())
    for k,v in base.state_dict().items():torch.testing.assert_close(m.state_dict()[k],v,rtol=0,atol=0)
    b=next(iter(dm.test_dataloader()));m.eval()
    o=m(b);altered=dict(b,target_reg=b['target_reg']+1e8,target_change=1-b['target_change'])
    key='change_logits' if task=='gate_only' else 'prediction'
    torch.testing.assert_close(o[key],m(altered)[key])
    loss,mask=objective(o,b,task);assert mask.any();loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    shared=[(n,p) for n,p in m.named_parameters() if not n.startswith('change_head.') and p.grad is not None]
    assert shared, 'BCE must propagate into shared backbone'
    assert sum(p.grad.abs().sum() for n,p in shared)>0
    if task=='gate_only':
        assert m.change_head.bias.grad.abs().sum()>0
        # The readout may also be used upstream by some architectures; in B its
        # scale-0 value projection is only the regression output branch.
        projection=m.context_tower.timemixer_backbone.timemixer.projection_layer
        assert all(p.grad is None for p in projection.parameters())
    optimizer=torch.optim.Adam(m.parameters(),lr=1e-4,weight_decay=.05)
    result=run_epoch(m,[b],task,torch.device('cpu'),optimizer)
    assert result['optimizer_steps']==1
    m.zero_grad(set_to_none=True)
    # Even with populated optimizer momentum, a batch with no supervision cannot step.
    empty=dict(b,mask_change=torch.zeros_like(b['mask_change']))
    before={k:v.clone() for k,v in m.state_dict().items()}
    opt_before=deepcopy(optimizer.state_dict())
    result=run_epoch(m,[empty],task,torch.device('cpu'),optimizer)
    assert result['optimizer_steps']==0 and result['skipped_empty_batches']==1
    for k,v in before.items():torch.testing.assert_close(m.state_dict()[k],v,rtol=0,atol=0)
    for k,v in opt_before['state'].items():
        for name,item in v.items():torch.testing.assert_close(optimizer.state_dict()['state'][k][name],item,rtol=0,atol=0)
    metrics=export_split(m,[b],task,dm,torch.device('cpu'),tmp_path,'tiny')
    assert metrics['selection_metric']==('bce' if task=='gate_only' else 'changed_query_nrmse')
    file=next(tmp_path.glob('tiny_*.csv.gz'))
    with gzip.open(file,'rt') as f:rows=list(csv.DictReader(f))
    assert len(rows)==int(b['mask_reg'].sum())
    if task=='gate_only':assert 'prediction' not in rows[0] and 'change_probability' in rows[0]
    else:assert 'prediction' in rows[0]
