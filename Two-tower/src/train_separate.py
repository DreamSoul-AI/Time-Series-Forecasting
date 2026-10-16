"""Two independent from-scratch experiments. No combined forecast or joint loss."""
from pathlib import Path
import argparse,csv,gzip,json,time,datetime,math,os
import torch
import train
from casas.separate_objectives import objective,Metrics
from casas.last_prediction import query_last


def save_json(path, value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def run_epoch(model, loader, task, device, optimizer=None, epoch=0):
    model.train(optimizer is not None)
    metrics=Metrics(task);steps=skips=0;start=time.time()
    with torch.set_grad_enabled(optimizer is not None):
        for index,cpu in enumerate(loader):
            batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in cpu.items()}
            outputs=model(batch);loss,mask=objective(outputs,batch,task)
            metrics.update(outputs,batch,loss,mask,model.cfg.num_sensors)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if loss is None:
                    skips+=1
                else:
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                    optimizer.step();steps+=1
            if optimizer is not None and (index+1)%10==0:
                eta=(time.time()-start)/(index+1)*(len(loader)-index-1)
                value=float(loss.detach()) if loss is not None else None
                print(f'Epoch {epoch} | Batch {index+1}/{len(loader)} | {task} loss={value} | ETA={int(eta)}s',flush=True)
    result=metrics.result();result.update(optimizer_steps=steps,skipped_empty_batches=skips,seconds=time.time()-start)
    return result


@torch.inference_mode()
def export_split(model,loader,task,dm,device,output,prefix):
    model.eval();metrics=Metrics(task);sample_offset=0
    names={i:n for n,i in dm.sensor_vocab.items()}
    fields=['sample_id','query_slot','device_name','query_time','horizon_sec','label','last','has_history','true_changed']
    fields += ['change_probability','predict_changed'] if task=='gate_only' else ['prediction','error']
    path=output/(prefix+('_classification.csv.gz' if task=='gate_only' else '_predictions.csv.gz'))
    with gzip.open(path,'wt',newline='') as file:
        writer=csv.writer(file);writer.writerow(fields)
        for cpu in loader:
            b={k:v.to(device) if torch.is_tensor(v) else v for k,v in cpu.items()}
            o=model(b);loss,mask=objective(o,b,task);metrics.update(o,b,loss,mask,model.cfg.num_sensors)
            valid=b['mask_reg'];positions=valid.nonzero().cpu().numpy();ids=b['query_sensor'][valid].cpu().numpy()
            y=dm.inverse_transform_values(b['target_reg'].squeeze(-1)[valid].cpu().numpy(),ids)
            last=query_last(b,model.cfg.num_sensors)
            last_raw=dm.inverse_transform_values(last.value.squeeze(-1)[valid].cpu().numpy(),ids)
            known=b['mask_change'][valid].cpu().numpy();changed=b['target_change'].squeeze(-1)[valid].cpu().numpy()
            qt=b['query_time'][valid].cpu().numpy();hz=(b['query_time']-b['anchor_time'][:,None])[valid].cpu().numpy()
            if task=='gate_only':prob=o['change_logits'].sigmoid().squeeze(-1)[valid].cpu().numpy()
            else:pred=dm.inverse_transform_values(o['prediction'].squeeze(-1)[valid].cpu().numpy(),ids)
            for j,(sample,slot) in enumerate(positions):
                row=[sample_offset+int(sample),int(slot),names[int(ids[j])],float(qt[j]),float(hz[j]),
                     float(y[j]),float(last_raw[j]),bool(known[j]),int(changed[j]) if known[j] else '']
                row += [float(prob[j]),bool(prob[j]>.5)] if task=='gate_only' else [float(pred[j]),float(pred[j]-y[j])]
                writer.writerow(row)
            sample_offset+=valid.shape[0]
    result=metrics.result();save_json(output/f'{prefix}_metrics.json',result)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
    cfg=train.prepare_runtime_paths(train.load_config(args.config));task=cfg['experiment']['task']
    assert task in {'gate_only','change_only'}
    assert cfg['query_config']['change_threshold_train_sigma']==.5
    assert cfg['query_config']['emit_last_change_targets']
    assert cfg['model']['sample_device_normalization'] and not cfg['model']['timemixer_internal_normalization']
    assert cfg['dataset']['value_normalization']=='per_device'
    assert not cfg['model'].get('freeze_context',False) and not cfg['model'].get('context_pretrained_ckpt')
    assert not cfg['checkpoint'].get('resume',False)
    device=train.resolve_training_device(cfg['train']);assert device.type=='cuda','Production runs require GPU'
    output=Path(cfg['checkpoint']['dir']);output.mkdir(parents=True,exist_ok=False)
    train.set_random_seed(cfg['control']['seed']);torch.set_num_threads(2)
    print('Independent task',task,'CUDA',torch.cuda.get_device_name(device),flush=True)
    dm=train.create_data_module(cfg);dm.setup()
    cfg['model'].update(num_sensors=len(dm.sensor_vocab),semantic_device_names=[n for n,i in sorted(dm.sensor_vocab.items(),key=lambda x:x[1])])
    model=train.create_model(cfg,device)
    assert (model.change_head is not None)==(task=='gate_only')
    print('Windows',len(dm.train_dataset),len(dm.val_dataset),len(dm.test_dataset),flush=True)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg['optimizer']['lr'],weight_decay=cfg['optimizer']['weight_decay'])
    scheduler=train.create_scheduler(optimizer,cfg['scheduler'])
    loaders={'train':dm.train_dataloader(),'val':dm.val_dataloader(),'test':dm.test_dataloader()}
    save_json(output/'config.json',cfg)
    save_json(output/'normalization.json',{'per_device_train_stats':dm.value_stats_by_sensor,'internal_norm':False,'sample_device_norm':True})
    history=[];best=math.inf;best_epoch=None;bad=0;started=time.time()
    (output/'checkpoints').mkdir()
    for epoch in range(1,cfg['train']['epochs']+1):
        lr=optimizer.param_groups[0]['lr'];tr=run_epoch(model,loaders['train'],task,device,optimizer,epoch)
        va=run_epoch(model,loaders['val'],task,device)
        value=va['selection_value'];assert value is not None and math.isfinite(value)
        row=dict(epoch=epoch,lr=lr,train=tr,val=va,total_seconds=time.time()-started)
        history.append(row);save_json(output/'training_history.json',{'task':task,'epochs':history})
        print('EPOCH_RESULT',json.dumps(row),flush=True)
        if value<best:
            best=value;best_epoch=epoch;bad=0
            tmp=output/'checkpoints/best_model.tmp'
            torch.save({'epoch':epoch,'model_state_dict':model.state_dict(),'selection_metric':va['selection_metric'],
                        'selection_value':value,'config':cfg},tmp)
            tmp.replace(output/'checkpoints/best_model.pt')
        else:bad+=1
        if scheduler is not None:scheduler.step()
        save_json(output/'progress.json',dict(status='training',epoch=epoch,best_epoch=best_epoch,epochs_since_best=bad,best_selection_value=best))
        if cfg['train']['early_stop'] and bad>=cfg['train']['patience']:break
    ck=torch.load(output/'checkpoints/best_model.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model_state_dict']);del ck
    save_json(output/'progress.json',dict(status='exporting',best_epoch=best_epoch))
    exports={split:export_split(model,loaders[split],task,dm,device,output,'best_model_'+split) for split in ['val','test']}
    summary=dict(status='completed',task=task,actual_epochs=len(history),best_epoch=best_epoch,selection_metric=history[0]['val']['selection_metric'],
                 best_selection_value=best,total_seconds=time.time()-started,finished_at=datetime.datetime.now().astimezone().isoformat(),exports=exports)
    save_json(output/'training_summary.json',summary);save_json(output/'progress.json',summary)
    print('COMPLETED',json.dumps(summary),flush=True)

if __name__=='__main__':main()
