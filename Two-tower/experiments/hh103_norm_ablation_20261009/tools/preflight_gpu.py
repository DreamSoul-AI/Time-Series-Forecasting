"""Verify immutable inputs, controlled configs, and a real batch per arm (no updates)."""
from pathlib import Path
import sys, json, hashlib, gc
from copy import deepcopy
import torch, yaml

ROOT=Path(__file__).resolve().parents[1]
BASE=Path('/root/autodl-tmp/hh103_inverse_affine_20261005')
sys.path.insert(0,str(ROOT/'src'))
import train
from casas.sample_device_normalization import normalize_context, restore_queries

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

base=yaml.safe_load((ROOT/'original/base.yml').read_text())
assert base == yaml.safe_load((BASE/'configs/loo_hh103_inverse_affine.yml').read_text())
previous=json.loads((BASE/'checks/preflight.json').read_text())
for record in previous['files'].values():
    assert sha(record['path'])==record['sha256'],record['path']
modified={'src/model/timemixer.py','src/casas/dual_tower_model.py','src/train.py'}
for p in (BASE/'src').rglob('*.py'):
    rel=str(p.relative_to(BASE))
    assert sha(ROOT/'original'/rel)==sha(p),rel
    if rel not in modified:assert sha(ROOT/rel)==sha(p),rel
configs={}
for arm,sample in [('no_internal',False),('sample_device',True)]:
    cfg=yaml.safe_load((ROOT/'configs'/f'{arm}.yml').read_text())
    expected=deepcopy(base)
    expected['model'].update(timemixer_internal_normalization=False,sample_device_normalization=sample)
    expected['checkpoint']['dir']=str(ROOT/'output'/arm)
    expected['experiment_note']=cfg['experiment_note']
    assert cfg==expected,arm
    configs[arm]=train.prepare_runtime_paths(cfg)
assert torch.cuda.is_available()
torch.set_num_threads(2)
train.set_random_seed(2)
dm=train.create_data_module(configs['no_internal']);dm.setup()
assert not dm.uses_context_normalization
assert len(dm.train_dataset)==221114 and len(dm.val_dataset)==33739 and len(dm.test_dataset)==2311
assert set(dm.train_dataset.group_vocab)=={'hh101','hh102','hh104','hh105','hh106'}
names=[n for n,i in sorted(dm.sensor_vocab.items(),key=lambda x:x[1])]
assert len(names)==119
cpu=next(iter(dm.train_dataloader()))
batch={k:v.cuda() if torch.is_tensor(v) else v for k,v in cpu.items()}
results={}; initial_hashes=[]
for arm,cfg in configs.items():
    cfg['model'].update(num_sensors=len(names),semantic_device_names=names)
    train.set_random_seed(2)
    model=train.create_model(cfg,torch.device('cuda'));model.train()
    h=hashlib.sha256()
    for n,p in model.state_dict().items():
        h.update(n.encode());h.update(p.detach().cpu().numpy().tobytes())
    initial_hashes.append(h.hexdigest())
    norms=model.context_tower.timemixer_backbone.timemixer.normalize_layers
    assert all(not n.enabled for n in norms)
    calls=[]
    def norm_hook(m,args,out):
        assert out is args[0]
        calls.append(args[1])
    handles=[n.register_forward_hook(norm_hook) for n in norms]
    core=model._forward_core; captured={}
    def traced_core(b):
        captured['context_value']=b['context_value'].detach()
        out=core(b)
        captured['prediction']=out['prediction'].detach()
        return out
    model._forward_core=traced_core
    torch.cuda.reset_peak_memory_stats()
    pred=model(batch)['prediction']
    if arm=='sample_device':
        normed,stats=normalize_context(batch,len(names))
        torch.testing.assert_close(captured['context_value'],normed['context_value'])
        expected=restore_queries(captured['prediction'],batch,stats)
    else:
        expected=captured['prediction']
        torch.testing.assert_close(captured['context_value'],batch['context_value'])
    torch.testing.assert_close(pred.detach(),expected)
    assert 'norm' in calls and 'denorm' in calls
    mask=batch['mask_reg'].bool()
    loss=(pred[mask]-batch['target_reg'][mask]).square().mean()
    assert torch.isfinite(pred).all() and torch.isfinite(loss)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    assert all(p.grad is None for n in norms for p in n.parameters())
    results[arm]=dict(status='passed',optimizer_steps=0,batch_size=int(pred.shape[0]),
        valid_queries=int(mask.sum()),loss=float(loss.detach()),grad_norm=float(grad),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated(),
        all_internal_normalization_calls_identity=True,prediction_in_fixed_train_z_units=True,
        initial_state_sha256=h.hexdigest())
    print(json.dumps({arm:results[arm]}),flush=True)
    for handle in handles:handle.remove()
    model._forward_core=core
    del model,core,pred,loss,expected,captured,handles,norms
    gc.collect();torch.cuda.empty_cache()
assert initial_hashes[0]==initial_hashes[1]
# Audit actual target query coverage / fallbacks without model inference.
total=0; no_history=0; singleton=0; constant=0; max_roundtrip_error=0.; fingerprint=hashlib.sha256()
for b in dm.test_dataloader():
    normed,stats=normalize_context(b,len(names))
    mask=b['mask_reg'].bool()
    ids=b['query_sensor'].long()
    counts=stats.count.gather(1,ids)
    total+=int(mask.sum());no_history+=int(((counts==0)&mask).sum())
    singleton+=int(((counts==1)&mask).sum())
    mean=stats.mean.gather(1,ids).unsqueeze(-1);std=stats.std.gather(1,ids).unsqueeze(-1)
    # Labels are used only to verify inverse units, NEVER to estimate statistics.
    roundtrip=restore_queries((b['target_reg']-mean)/std,b,stats)
    max_roundtrip_error=max(max_roundtrip_error,float((roundtrip[mask]-b['target_reg'][mask]).abs().max()))
    fingerprint.update(ids[mask].numpy().tobytes())
    fingerprint.update(b['query_time'][mask].numpy().tobytes())
assert total==62583 and max_roundtrip_error<1e-4
paths=list((ROOT/'src').rglob('*.py'))+list((ROOT/'configs').glob('*.yml'))
paths+=list((ROOT/'tools').glob('*.py'))+list((ROOT/'tests').glob('*.py'))
paths+=[ROOT/'run_experiments.py']
input_paths=[Path(r['path']) for n,r in previous['files'].items()
             if n in ['source_train','source_val','target_train_calibration','target_test','semantic_embeddings']]
manifest=dict(status='ready',arms=results,seed=2,batch_size=64,initial_weights_identical=True,
    source_windows=len(dm.train_dataset),validation_windows=len(dm.val_dataset),target_windows=len(dm.test_dataset),
    target_audit=dict(queries=total,no_context=no_history,singleton_context=singleton,
                      label_roundtrip_max_abs_error=max_roundtrip_error,query_order_sha256=fingerprint.hexdigest()),
    files={str(p):sha(p) for p in paths+input_paths})
(ROOT/'checks/preflight.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2),flush=True)
