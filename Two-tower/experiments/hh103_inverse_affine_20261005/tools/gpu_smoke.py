"""One real batch forward/backward, no optimizer updates or saved model weights."""
from pathlib import Path
import sys,json
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import train

assert torch.cuda.is_available()
torch.set_num_threads(2)
train.set_random_seed(2)
cfg=train.prepare_runtime_paths(train.load_config(str(ROOT/'configs/loo_hh103_inverse_affine.yml')))
dm=train.create_data_module(cfg);dm.setup()
names=[n for n,i in sorted(dm.sensor_vocab.items(),key=lambda x:x[1])]
cfg['model']['num_sensors']=len(names);cfg['model']['semantic_device_names']=names
model=train.create_model(cfg,torch.device('cuda'));model.train()
norms=model.context_tower.timemixer_backbone.timemixer.normalize_layers
assert all(n.denorm_mode=='inverse_affine' for n in norms)
calls=[]
def hook(m,args,out):
    if len(args)>1 and args[1]=='denorm':calls.append(id(m))
handles=[n.register_forward_hook(hook) for n in norms]
cpu=next(iter(dm.train_dataloader()))
b={k:v.cuda() if torch.is_tensor(v) else v for k,v in cpu.items()}
pred=model(b)['prediction'];mask=b['mask_reg'].bool()
loss=(pred[mask]-b['target_reg'][mask]).square().mean()
assert torch.isfinite(pred).all() and torch.isfinite(loss)
loss.backward()
norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
assert id(norms[0]) in calls
assert norms[0].weight.grad is not None and torch.isfinite(norms[0].weight.grad).all()
result=dict(status='passed',optimizer_steps=0,seed=2,batch_size=int(pred.shape[0]),
    query_slots=int(pred.shape[1]),valid_queries=int(mask.sum()),loss=float(loss.detach()),
    grad_norm_before_clip=float(norm),denorm_modes=[n.denorm_mode for n in norms],
    actual_scale0_denorm_called=True,parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
    peak_cuda_memory_bytes=torch.cuda.max_memory_allocated())
(ROOT/'checks/gpu_smoke.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
