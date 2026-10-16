"""Check B controls, immutable inputs, raw labels and actual batch-64 GPU backward."""
from pathlib import Path
from copy import deepcopy
import sys,json,hashlib,gc
import torch,yaml
R=Path(__file__).resolve().parents[1]
BASE=Path('/root/autodl-tmp/hh103_norm_ablation_20261009')
sys.path.insert(0,str(R/'src'))
import train
from casas.last_prediction import query_last,forecast_loss
from casas.sample_device_normalization import normalize_context,restore_queries

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

base=yaml.safe_load((R/'original/base.yml').read_text())
assert base==yaml.safe_load((BASE/'configs/sample_device.yml').read_text())
prior=json.loads((BASE/'checks/preflight.json').read_text())
for p,h in prior['files'].items():assert sha(p)==h,p
modified={'src/train.py','src/casas/dataset.py','src/casas/data_module.py','src/casas/dual_tower_model.py'}
for p in (BASE/'src').rglob('*.py'):
 rel=str(p.relative_to(BASE));assert sha(R/'original'/rel)==sha(p),rel
 if rel not in modified:assert sha(R/rel)==sha(p),rel
configs={}
for arm in ['classification_gate','last_residual']:
 c=yaml.safe_load((R/'configs'/f'{arm}.yml').read_text())
 expected=deepcopy(base)
 expected['model'].update(last_strategy=arm,change_gate_probability=.5)
 expected['query_config'].update(emit_last_change_targets=True,change_threshold_train_sigma=.25)
 expected['loss']['binary_weight']=1. if arm=='classification_gate' else 0.
 expected['checkpoint']['dir']=str(R/'output'/arm)
 expected['experiment_note']=c['experiment_note']
 assert c==expected,arm
 assert not c['checkpoint'].get('resume') and not c['model'].get('context_pretrained_ckpt')
 configs[arm]=train.prepare_runtime_paths(c)
assert torch.cuda.is_available();torch.set_num_threads(2);train.set_random_seed(2)
dm=train.create_data_module(configs['classification_gate']);dm.setup()
assert [len(dm.train_dataset),len(dm.val_dataset),len(dm.test_dataset)]==[221114,33739,2311]
assert set(dm.train_dataset.group_vocab)=={'hh101','hh102','hh104','hh105','hh106'}
assert not dm.uses_context_normalization
names=[n for n,i in sorted(dm.sensor_vocab.items(),key=lambda x:x[1])];assert len(names)==119
cpu=next(iter(dm.train_dataloader()));batch={k:v.cuda() if torch.is_tensor(v) else v for k,v in cpu.items()}
results={};initial_hashes=[]
for arm,cfg in configs.items():
 cfg['model'].update(num_sensors=len(names),semantic_device_names=names)
 train.set_random_seed(2);m=train.create_model(cfg,torch.device('cuda'));m.train()
 h=hashlib.sha256()
 for n,p in m.state_dict().items():
  if n.startswith('change_head.'):continue
  h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
 initial_hashes.append(h.hexdigest())
 assert h.hexdigest()==prior['arms']['sample_device']['initial_state_sha256']
 norms=m.context_tower.timemixer_backbone.timemixer.normalize_layers
 assert all(not n.enabled for n in norms)
 core=m._forward_core;captured={}
 def traced(b):
  o=core(b);captured['prediction']=o['prediction'].detach();captured['context_value']=b['context_value'].detach();return o
 m._forward_core=traced
 torch.cuda.reset_peak_memory_stats();o=m(batch)
 normed,stats=normalize_context(batch,len(names));last=query_last(batch,len(names))
 torch.testing.assert_close(captured['context_value'],normed['context_value'])
 assert torch.equal(batch['mask_change'],batch['mask_reg'] & last.has_history)
 if arm=='classification_gate':
  torch.testing.assert_close(o['regression_prediction'],restore_queries(captured['prediction'],batch,stats))
  expected=torch.where(last.has_history.unsqueeze(-1)&(o['change_probability']<=.5),last.value,o['regression_prediction'])
 else:
  std=stats.std.gather(1,batch['query_sensor']).unsqueeze(-1)
  expected=last.value+captured['prediction']*std
 expected=expected.masked_fill(batch['query_mask'].unsqueeze(-1),0.)
 torch.testing.assert_close(o['prediction'],expected)
 criterion=train.MultiTaskLoss(train.LossConfig(**cfg['loss']))
 loss,parts=forecast_loss(o,batch,criterion)
 torch.testing.assert_close(loss,parts[3]+(parts[0] if arm=='classification_gate' else 0))
 assert torch.isfinite(loss) and torch.isfinite(o['prediction']).all()
 loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
 if arm=='classification_gate':assert sum(p.grad.abs().sum() for p in m.change_head.parameters() if p.grad is not None)>0
 assert all(p.grad is None for n in norms for p in n.parameters())
 diag=train.ForecastDiagnostics();diag.update(o,batch,parts)
 results[arm]=dict(status='passed',optimizer_steps=0,batch_size=64,loss=float(loss.detach()),
   diagnostics=diag.result(),grad_norm=float(grad),trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),
   peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),shared_initial_state_sha256=h.hexdigest())
 print(json.dumps({arm:results[arm]}),flush=True)
 m._forward_core=core
 del m,core,o,loss,parts,captured,norms,expected,criterion
 gc.collect();torch.cuda.empty_cache()
assert initial_hashes[0]==initial_hashes[1]
# All target queries: raw labels vs fixed training-z identity, context-only Last coverage.
counts=dict(queries=0,has_history=0,changed=0,boundary_rounding_disagreements=0)
fingerprint=hashlib.sha256()
for b in dm.test_dataloader():
 last=query_last(b,len(names));valid=b['mask_reg'];known=valid & last.has_history
 assert torch.equal(known,b['mask_change'])
 delta=(b['target_reg']-last.value).abs().squeeze(-1)
 mismatch=known & ((delta>.25)!=b['target_change'].squeeze(-1).bool())
 assert not (mismatch & ((delta-.25).abs()>1e-5)).any()
 counts['boundary_rounding_disagreements']+=int(mismatch.sum())
 counts['queries']+=int(valid.sum());counts['has_history']+=int(known.sum())
 counts['changed']+=int((known & b['target_change'].squeeze(-1).bool()).sum())
 fingerprint.update(b['query_sensor'][valid].numpy().tobytes());fingerprint.update(b['query_time'][valid].numpy().tobytes())
assert counts['queries']==62583 and counts['queries']-counts['has_history']==2548
assert fingerprint.hexdigest()==prior['target_audit']['query_order_sha256']
paths=list((R/'src').rglob('*.py'))+list((R/'configs').glob('*.yml'))+list((R/'tools').glob('*.py'))+list((R/'tests').glob('*.py'))+[R/'run_experiments.py']
inputs=[Path(p) for p in prior['files'] if not p.startswith(str(BASE))]
manifest=dict(status='ready',arms=results,seed=2,batch_size=64,training='from_scratch',
 shared_initial_weights_identical_to_B=True,target_audit=counts,
 source_windows=len(dm.train_dataset),validation_windows=len(dm.val_dataset),target_windows=len(dm.test_dataset),
 files={str(p):sha(p) for p in paths+inputs})
(R/'checks/preflight.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2),flush=True)
