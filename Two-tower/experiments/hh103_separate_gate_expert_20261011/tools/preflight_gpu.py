"""Actual B batch-64 forward/backward, no optimizer step; never run on CPU."""
from pathlib import Path
import sys,json,hashlib,gc
import torch,yaml
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'src'))
import train
from casas.separate_objectives import objective
from casas.last_prediction import query_last

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

assert torch.cuda.is_available(),'GPU unavailable: production preflight/training not started'
torch.set_num_threads(2)
prior=json.loads(Path('/root/autodl-tmp/hh103_norm_ablation_20261009/checks/preflight.json').read_text())
for p,h in prior['files'].items():assert sha(p)==h,p
cfgs={task:train.prepare_runtime_paths(yaml.safe_load((R/'configs'/f'{task}.yml').read_text())) for task in ['gate_only','change_only']}
dm=train.create_data_module(cfgs['gate_only']);dm.setup()
assert [len(dm.train_dataset),len(dm.val_dataset),len(dm.test_dataset)]==[221114,33739,2311]
assert set(dm.train_dataset.group_vocab)=={'hh101','hh102','hh104','hh105','hh106'}
names=[n for n,i in sorted(dm.sensor_vocab.items(),key=lambda x:x[1])];assert len(names)==119
train.set_random_seed(2)
cpu=next(iter(dm.train_dataloader()));batch={k:v.cuda() if torch.is_tensor(v) else v for k,v in cpu.items()}
last=query_last(batch,len(names));known=batch['mask_reg'] & last.has_history
assert torch.equal(known,batch['mask_change'])
delta=(batch['target_reg']-last.value).abs().squeeze(-1)
bad=known & ((delta>.5)!=batch['target_change'].squeeze(-1).bool())
assert not (bad & ((delta-.5).abs()>1e-5)).any()
results={}
for task,cfg in cfgs.items():
    cfg['model'].update(num_sensors=len(names),semantic_device_names=names)
    train.set_random_seed(2);m=train.create_model(cfg,torch.device('cuda'));m.train()
    h=hashlib.sha256()
    for n,p in m.state_dict().items():
        if n.startswith('change_head.'):continue
        h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
    assert h.hexdigest()==prior['arms']['sample_device']['initial_state_sha256']
    torch.cuda.reset_peak_memory_stats()
    o=m(batch);loss,mask=objective(o,batch,task);assert loss is not None and torch.isfinite(loss)
    loss.backward();norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    if task=='gate_only':
        assert sum(p.grad.abs().sum() for p in m.change_head.parameters() if p.grad is not None)>0
        assert all(p.grad is None for p in m.context_tower.timemixer_backbone.timemixer.projection_layer.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in m.named_parameters() if not n.startswith('change_head.'))
    results[task]=dict(status='passed',optimizer_steps=0,batch_size=64,supervised_queries=int(mask.sum()),loss=float(loss.detach()),grad_norm=float(norm),peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),shared_initial_sha256=h.hexdigest())
    print(json.dumps({task:results[task]}),flush=True)
    del m,o,loss,norm;gc.collect();torch.cuda.empty_cache()
(R/'checks/gpu_preflight.json').write_text(json.dumps(dict(status='passed',arms=results),indent=2)+'\n')
