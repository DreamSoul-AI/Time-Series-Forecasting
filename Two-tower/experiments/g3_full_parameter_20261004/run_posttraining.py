"""Full-parameter frozen-critic pilot on the audited calibrated hh103 LOO base.

No training on import. Source train only for D/G; source validation selects
checkpoints including step zero; hh103 test is evaluated after both selections.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import train
from casas.evaluate import compute_train_device_stats, score_predictions
from g3_conditional_discriminator import ConditionalSequenceDiscriminator

BASE = Path('/root/autodl-tmp/hh103_per_device_train_norm_20261003')
SETTINGS = dict(seed=2, d_steps=500, d_batch=2, d_lr=2e-4,
                g_steps=200, micro_batch=2, accumulation=16, effective_batch=32,
                g_lr=1e-6, lambda_adv=0.01, eval_every=50, eval_batch=64,
                g_dropout='train mode', grad_clip=1.0,
                g_optimizer='Adam, betas=(0.9,0.999), weight_decay=0',
                d_optimizer='Adam, betas=(0.5,0.999), weight_decay=0',
                best_includes_step_zero=True, critic_frozen_during_g=True)


def dump(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def state(module):
    return {n: v.detach().cpu().clone() for n, v in module.state_dict().items()}


def tensor_hash(module):
    h = hashlib.sha256()
    for n, t in module.state_dict().items():
        h.update(n.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def restore_trainable(model, names):
    names = set(names)
    for n, p in model.named_parameters():
        p.requires_grad_(n in names)
    assert {n for n, p in model.named_parameters() if p.requires_grad} == names


def to_device(batch):
    return {k: v.to('cuda', non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


def schedule(n, count, seed):
    rng = np.random.default_rng(seed)
    result = []
    while len(result) < count:
        result.extend(rng.permutation(n).tolist())
    return np.asarray(result[:count], dtype=np.int64)


def loader(dm, plan, batch_size):
    collate = dm.train_dataloader().collate_fn
    return DataLoader(dm.train_dataset,
                      batch_sampler=plan.reshape(-1, batch_size).tolist(),
                      collate_fn=collate, num_workers=2, pin_memory=True,
                      generator=torch.Generator().manual_seed(90210))


def semantic_table(cfg, names):
    with np.load(cfg['model']['semantic_device_embedding_path'], allow_pickle=True) as a:
        lookup = {str(n.decode() if isinstance(n, bytes) else n): i
                  for i, n in enumerate(a['sensor_names'].reshape(-1))}
        return torch.tensor(np.stack([a['embeddings'][lookup[n]] for n in names]),
                            dtype=torch.float32)


def build():
    cfg = train.prepare_runtime_paths(train.load_config(str(ROOT/'configs/base.yml')))
    assert cfg['dataset']['value_normalization'] == 'per_device'
    assert cfg['model']['time_feature_scale_mode'] == 'valid_tokens'
    assert cfg['model']['timemixer_denorm_mode'] == 'legacy'
    data = Path(cfg['dataset']['data_dir'])
    expected_source = {'hh101', 'hh102', 'hh104', 'hh105', 'hh106'}
    for key in ['train_csv', 'val_csv']:
        houses = set(pd.read_csv(data/cfg['dataset'][key], usecols=['d_name'])
                     .d_name.str.split(':').str[0])
        assert houses == expected_source, (key, houses)
    assert cfg['dataset']['normalization_stats_csv'] == [
        'multi_loo_hh103_d30_train.csv', 'single_hh103_d30_train.csv']
    cfg['dataset']['num_workers'] = 2
    dm = train.create_data_module(cfg)
    dm.setup()
    names = [n for n, i in sorted(dm.sensor_vocab.items(), key=lambda x: x[1])]
    cfg['model']['num_sensors'] = len(names)
    cfg['model']['semantic_device_names'] = names
    model = train.create_model(cfg, torch.device('cuda'))
    ckpt_path = BASE/'output/loo_hh103_per_device_train/checkpoints/best_model.pt'
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    assert ckpt['epoch'] == 6
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    del ckpt
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    d = ConditionalSequenceDiscriminator(semantic_table(cfg, names), hidden=128,
            nhead=4, num_layers=2, ff_dim=256, dropout=0.1,
            max_history_tokens=None).cuda()
    reference = compute_train_device_stats(data/cfg['dataset']['train_csv'])
    return cfg, dm, names, model, d, trainable, reference, ckpt_path


@torch.no_grad()
def validate(model, dm, names, reference):
    """Pooled raw errors and common train-std errors over every valid query."""
    model.eval()
    std_model = np.array([dm.value_stats_by_sensor.get(n, (dm.value_mean, dm.value_std))[1]
                          for n in names], dtype=np.float64)
    std_ref = np.array([reference.get(n, {}).get('train_std', np.nan) for n in names])
    count = np.zeros(len(names), dtype=np.int64)
    sse = np.zeros(len(names)); sae = np.zeros(len(names))
    for cpu in dm.val_dataloader():
        b = to_device(cpu); mask = b['mask_reg'].bool()
        pred = model(b)['prediction']
        diff = (pred-b['target_reg']).squeeze(-1)[mask].double().cpu().numpy()
        ids = b['query_sensor'][mask].cpu().numpy()
        raw = diff * std_model[ids]
        count += np.bincount(ids, minlength=len(names))
        sse += np.bincount(ids, weights=raw**2, minlength=len(names))
        sae += np.bincount(ids, weights=np.abs(raw), minlength=len(names))
    active = count > 0
    assert np.all(np.isfinite(std_ref[active]) & (std_ref[active] > 0))
    nr = np.sqrt(sse[active]/count[active])/std_ref[active]
    return dict(pooled_nrmse=float(np.sqrt(np.sum(sse[active]/std_ref[active]**2)/count.sum())),
                macro_nrmse=float(nr.mean()), raw_rmse=float(np.sqrt(sse.sum()/count.sum())),
                raw_mae=float(sae.sum()/count.sum()), num_queries=int(count.sum()))


def choose_best(best_value, value):
    return bool(np.isfinite(value) and value < best_value)


def loss_parts(pred, batch, critic=None):
    mask = batch['mask_reg'].bool()
    mse_sum = (pred.squeeze(-1)[mask]-batch['target_reg'].squeeze(-1)[mask]).square().sum()
    if critic is None:
        adv_sum = pred.sum()*0
    else:
        logits = critic(batch, pred).reshape(-1)
        keep = mask.any(dim=1)
        adv_sum = F.binary_cross_entropy_with_logits(logits[keep],
                    torch.ones_like(logits[keep]), reduction='sum')
    return mse_sum, adv_sum


def gradient_diagnostic(mse, weighted_adv, named):
    params = [p for n, p in named]
    gm = torch.autograd.grad(mse, params, retain_graph=True, allow_unused=True)
    ga = torch.autograd.grad(weighted_adv, params, retain_graph=True, allow_unused=True)
    def norm(gs):
        return float(sum(g.detach().double().square().sum() for g in gs if g is not None).sqrt())
    m, a = norm(gm), norm(ga)
    dot = float(sum((x.detach().double()*y.detach().double()).sum()
                    for x, y in zip(gm, ga) if x is not None and y is not None))
    return dict(mse_grad_norm=m, weighted_adv_grad_norm=a,
                weighted_adv_to_mse_grad_ratio=a/max(m, 1e-30),
                gradient_cosine=dot/max(a*m, 1e-30))


def train_d(model, d, dm, out):
    model.eval(); model.requires_grad_(False); d.train()
    opt = torch.optim.Adam(d.parameters(), lr=SETTINGS['d_lr'], betas=(0.5, 0.999))
    plan = schedule(len(dm.train_dataset), SETTINGS['d_steps']*2, 1002)
    train.set_random_seed(1002)
    records=[]
    for step, cpu in enumerate(loader(dm, plan, 2), 1):
        b=to_device(cpu)
        assert b['mask_reg'].any(dim=1).all()
        with torch.no_grad(): fake=model(b)['prediction']
        real_logits=d(b,b['target_reg']).reshape(-1)
        fake_logits=d(b,fake.detach()).reshape(-1)
        loss=F.binary_cross_entropy_with_logits(real_logits,torch.ones_like(real_logits))
        loss=loss+F.binary_cross_entropy_with_logits(fake_logits,torch.zeros_like(fake_logits))
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        acc=0.5*((real_logits>0).float().mean()+(fake_logits<0).float().mean())
        records.append(dict(step=step, loss=float(loss.detach()), accuracy=float(acc)))
        if step==1 or step%50==0:
            print('D',records[-1],flush=True);dump(out/'d_history.json',records)
    torch.save(dict(state_dict=state(d),config=d.get_config(),history=records),out/'discriminator_stage1.pt')
    d.eval();d.requires_grad_(False)
    for p in d.parameters():p.grad=None


@torch.no_grad()
def audit_d(model, d, dm):
    """Same frozen critic, eval mode, fixed source train/val windows; no selection."""
    model.eval(); d.eval()
    result={}
    for split,ds in [('source_train',dm.train_dataset),('source_val',dm.val_dataset)]:
        indices=schedule(len(ds),256,4002)
        dl=DataLoader(ds,batch_sampler=indices.reshape(-1,2).tolist(),
            collate_fn=dm.train_dataloader().collate_fn,num_workers=2,
            generator=torch.Generator().manual_seed(4002))
        real=[];fake=[]
        for cpu in dl:
            b=to_device(cpu)
            real.extend(d(b,b['target_reg']).reshape(-1).cpu().tolist())
            fake.extend(d(b,model(b)['prediction']).reshape(-1).cpu().tolist())
        r=np.asarray(real);f=np.asarray(fake)
        result[split]=dict(windows=len(r),real_accuracy=float((r>0).mean()),
            fake_accuracy=float((f<0).mean()),balanced_accuracy=float(((r>0).mean()+(f<0).mean())/2),
            paired_real_above_fake=float((r>f).mean()),mean_real_logit=float(r.mean()),
            mean_fake_logit=float(f.mean()),dataset_indices=indices.tolist())
    return result


def train_g(arm, model, d, dm, names, trainable, reference, base, baseline, plan, out):
    model.load_state_dict(base,strict=True);restore_trainable(model,trainable)
    d.eval();d.requires_grad_(False)
    d_hash=tensor_hash(d)
    named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
    opt=torch.optim.Adam([p for n,p in named],lr=SETTINGS['g_lr'])
    best=baseline['pooled_nrmse'];best_step=0
    best_path=out/(arm+'_best.pt')
    torch.save(dict(model_state_dict=base,step=0,source_val=baseline),best_path)
    history=[dict(step=0,source_val=baseline)]
    train.set_random_seed(3002)
    it=iter(loader(dm,plan,SETTINGS['micro_batch']))
    model.train()
    for step in range(1,SETTINGS['g_steps']+1):
        micro=[next(it) for _ in range(SETTINGS['accumulation'])]
        nq=sum(int(b['mask_reg'].sum()) for b in micro)
        nw=sum(int(b['mask_reg'].any(dim=1).sum()) for b in micro)
        assert nq>0 and nw==SETTINGS['effective_batch']
        opt.zero_grad(set_to_none=True);mse_total=0.;adv_total=0.;diag=None
        for j,cpu in enumerate(micro):
            b=to_device(cpu);pred=model(b)['prediction']
            ms,ad=loss_parts(pred,b,d if arm=='g3' else None)
            ml=ms/nq;al=SETTINGS['lambda_adv']*ad/nw
            if arm=='g3' and j==0 and (step==1 or step%50==0):
                diag=gradient_diagnostic(ml,al,named)
            loss=ml+al
            assert torch.isfinite(loss), (arm,step)
            loss.backward();mse_total+=float(ml.detach());adv_total+=float(ad.detach())/nw
        norm=torch.nn.utils.clip_grad_norm_([p for n,p in named],SETTINGS['grad_clip'],error_if_nonfinite=True)
        if step==1:
            active=[n for n,p in named if p.grad is not None and bool(torch.any(p.grad!=0))]
            assert any('context' in n and 'projection_layer' not in n for n in active)
            assert any('query' in n for n in active), active
            dump(out/(arm+'_gradient_coverage.json'),dict(trainable_names=trainable,
                active_gradient_names=active,trainable_parameters=sum(p.numel() for n,p in named)))
        opt.step()
        rec=dict(step=step,mse=mse_total,adv=adv_total,weighted_adv=SETTINGS['lambda_adv']*adv_total,
                 loss=mse_total+SETTINGS['lambda_adv']*adv_total,grad_norm_before_clip=float(norm))
        if diag is not None:rec['gradient_diagnostic_first_microbatch']=diag
        if step==1 or step%SETTINGS['eval_every']==0:
            # Keep dropout RNG independent of validation internals and the other arm.
            with torch.random.fork_rng(devices=[0]):
                metrics=validate(model,dm,names,reference)
            rec['source_val']=metrics
            if choose_best(best,metrics['pooled_nrmse']):
                best=metrics['pooled_nrmse'];best_step=step
                torch.save(dict(model_state_dict=state(model),step=step,source_val=metrics),best_path)
            model.train()
        history.append(rec)
        if step==1 or step%10==0:
            print(arm,rec,'best_step',best_step,flush=True)
            dump(out/(arm+'_history.json'),history)
    assert tensor_hash(d)==d_hash and all(p.grad is None for p in d.parameters())
    torch.save(dict(model_state_dict=state(model),step=SETTINGS['g_steps']),out/(arm+'_final.pt'))
    changed=[n for n,p in model.named_parameters() if n in trainable and not torch.equal(p.detach().cpu(),base[n])]
    summary=dict(best_step=best_step,best_source_val_pooled_nrmse=best,
                 trainable_parameter_count=sum(p.numel() for n,p in named),
                 changed_parameter_names=changed,critic_unchanged=True)
    dump(out/(arm+'_summary.json'),summary)
    return summary


def export_test(model,dm,names,reference,arm,out):
    model.eval()
    pred,label,meta=train.collect_split_predictions(model,dm.test_dataloader(),torch.device('cuda'))
    ids=meta['device_ids']
    frame=pd.DataFrame(dict(index=np.arange(len(ids)),query_time=meta['query_times'],
         device_id=ids,device_name=[names[i] for i in ids],horizon_sec=meta['horizons'],
         label=dm.inverse_transform_values(label,ids),prediction=dm.inverse_transform_values(pred,ids)))
    csv=out/(arm+'_test_predictions.csv');frame.to_csv(csv,index=False,float_format='%.6f')
    metrics=score_predictions(csv,reference)
    dump(out/(arm+'_test_score.json'),metrics)
    return metrics


def smoke(model,d,dm,trainable,out):
    restore_trainable(model,trainable);model.train();d.eval();d.requires_grad_(False)
    for p in d.parameters():p.grad=None
    before=tensor_hash(d)
    b=to_device(next(iter(loader(dm,schedule(len(dm.train_dataset),2,2002),2))))
    pred=model(b)['prediction'];ms,ad=loss_parts(pred,b,d)
    loss=ms/b['mask_reg'].sum()+0.01*ad/2
    loss.backward()
    active=[n for n,p in model.named_parameters() if p.grad is not None and bool(torch.any(p.grad!=0))]
    assert any('context' in n and 'projection_layer' not in n for n in active)
    assert any('query' in n for n in active)
    assert tensor_hash(d)==before and all(p.grad is None for p in d.parameters())
    assert torch.isfinite(loss)
    result=dict(status='passed',optimizer_steps=0,loss=float(loss.detach()),
                trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
                active_gradient_names=active,critic_unchanged=True,
                peak_cuda_memory_bytes=torch.cuda.max_memory_allocated())
    dump(out,result);print('SMOKE_PASS',result['trainable_parameter_count'],flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    assert torch.cuda.is_available(),'CUDA required'
    torch.set_num_threads(2);train.set_random_seed(2)
    cfg,dm,names,model,d,trainable,reference,ckpt_path=build()
    if args.smoke:
        smoke(model,d,dm,trainable,ROOT/'smoke_result.json');return
    out=ROOT/'output';out.mkdir(exist_ok=False)
    base=state(model)
    plan=schedule(len(dm.train_dataset),SETTINGS['g_steps']*SETTINGS['effective_batch'],2002)
    np.save(out/'g_batch_plan.npy',plan)
    effective=dict(settings=SETTINGS,base_checkpoint=str(ckpt_path),base_checkpoint_sha256=sha(ckpt_path),
        source_config=cfg,source_config_sha256=sha(ROOT/'configs/base.yml'),
        runner_sha256=sha(__file__),critic_sha256=sha(ROOT/'src/g3_conditional_discriminator.py'),
        g_trainable_names=trainable,g_trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        fixed_parameter_names=[n for n,p in model.named_parameters() if not p.requires_grad],
        source_train_windows=len(dm.train_dataset),source_val_windows=len(dm.val_dataset),
        target_test_windows=len(dm.test_dataset),batch_plan_sha256=sha(out/'g_batch_plan.npy'),
        target_history_usage='fixed normalization calibration only, no target optimization or selection',
        changes_from_old_pilot=['new calibrated base and retrained D','all originally trainable G parameters',
          'G lr 4e-6 -> 1e-6','effective G batch 2 -> 32 with exact pooled accumulation',
          'G train mode dropout','step 0 eligible for best selection'])
    dump(out/'effective_config.json',effective)
    print('START',SETTINGS,flush=True)
    baseline=validate(model,dm,names,reference)
    assert abs(baseline['pooled_nrmse']-1.0932123917809564)<1e-5,baseline
    dump(out/'base_source_val.json',baseline);print('BASE_VAL',baseline,flush=True)
    train_d(model,d,dm,out)
    assert all(torch.equal(v,base[k]) for k,v in state(model).items()),'D training modified G'
    d_audit=audit_d(model,d,dm);dump(out/'d_fixed_eval_audit.json',d_audit)
    print('D_FIXED_EVAL',{k:v['balanced_accuracy'] for k,v in d_audit.items()},flush=True)
    arms={}
    for arm in ['mse_continuation','g3']:
        arms[arm]=train_g(arm,model,d,dm,names,trainable,reference,base,baseline,plan,out)
    # Target test labels are used only here, after both source-only selections.
    target_reference=compute_train_device_stats(Path(cfg['dataset']['data_dir'])/'single_hh103_d30_train.csv')
    results={}
    for arm in ['base','mse_continuation','g3']:
        weights=base if arm=='base' else torch.load(out/(arm+'_best.pt'),map_location='cpu',weights_only=False)['model_state_dict']
        model.load_state_dict(weights,strict=True)
        results[arm]=export_test(model,dm,names,target_reference,arm,out)
        print('TEST',arm,results[arm]['normalized'],flush=True)
    assert len({r['query_identity_hash'] for r in results.values()})==1
    expected=json.loads((BASE/'output/loo_hh103_per_device_train/offline_score.json').read_text())
    assert abs(results['base']['normalized']['pooled_nrmse']-expected['normalized']['pooled_nrmse'])<1e-5
    dump(out/'final_report.json',dict(status='completed',baseline_val=baseline,arms=arms,test=results,settings=SETTINGS))
    print('COMPLETE',flush=True)


if __name__=='__main__':main()
