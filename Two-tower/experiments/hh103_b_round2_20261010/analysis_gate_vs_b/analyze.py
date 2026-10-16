"""Read-only test-set comparison of B, joint regression output, hard gate and Last."""
from pathlib import Path
import sys,json,hashlib,os,time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];A=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'src'));import train
from casas.evaluate import compute_train_device_stats,score_predictions
plt.rcParams.update({'figure.dpi':140,'savefig.dpi':170,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
torch.set_num_threads(2)
config=train.prepare_runtime_paths(train.load_config(str(R/'configs/classification_gate.yml')))
config['dataset'].update(batch_size=8,num_workers=1)
dm=train.create_data_module(config);dm.setup()
names=np.array([n for n,i in sorted(dm.sensor_vocab.items(),key=lambda kv:kv[1])])
config['model'].update(num_sensors=len(names),semantic_device_names=names.tolist())
model=train.create_model(config,torch.device('cuda'))
checkpoint=R/'output/classification_gate/checkpoints/best_model.pt'
ck=torch.load(checkpoint,map_location='cpu',weights_only=False);model.load_state_dict(ck['model_state_dict']);model.eval();del ck
frames=[];sample_offset=0;start=time.time()
with torch.inference_mode():
 for i,b in enumerate(dm.test_dataloader()):
  b={k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items()};o=model(b)
  mask=b['mask_reg'];B,Q=mask.shape
  def masked(x):
   if x.ndim==3:x=x.squeeze(-1)
   return x[mask].detach().cpu().numpy()
  ids=masked(b['query_sensor']);raw=lambda x:dm.inverse_transform_values(masked(x),ids)
  f=pd.DataFrame(dict(sample_id=masked(torch.arange(sample_offset,sample_offset+B,device='cuda')[:,None].expand(B,Q)),
     query_slot=masked(torch.arange(Q,device='cuda')[None,:].expand(B,Q)),device_id=ids,device_name=names[ids],
     query_time=masked(b['query_time']),anchor_time=masked(b['anchor_time'][:,None].expand(B,Q)),
     label=raw(b['target_reg']),last=raw(o['last_value']),joint_regression=raw(o['regression_prediction']),
     gated=raw(o['prediction']),has_history=masked(o['has_last']).astype(bool),
     change_probability=masked(o['change_probability']),true_changed=masked(b['target_change']).astype(bool)))
  f['horizon_sec']=f.query_time-f.anchor_time;frames.append(f);sample_offset+=B
  if i%40==0:print('INFERENCE',i,len(dm.test_dataloader()),round(time.time()-start,1),flush=True)
df=pd.concat(frames,ignore_index=True);assert len(df)==62583
# Exact row alignment (including forecast origin) with both original exports.
for name,path in [('B',Path('/root/autodl-tmp/hh103_norm_ablation_20261009/output/sample_device/best_model_test_predictions.csv')),
                  ('gated_export',R/'output/classification_gate/best_model_test_predictions.csv')]:
 ref=pd.read_csv(path);assert len(ref)==len(df) and np.array_equal(ref.device_name,df.device_name)
 for key in ['query_time','horizon_sec','label']:np.testing.assert_allclose(df[key],ref[key],atol=1e-4,rtol=0)
 if name=='B':df['B']=ref.prediction.values
 else:np.testing.assert_allclose(df.gated,ref.prediction,atol=5e-4,rtol=1e-5)
stats=compute_train_device_stats(Path(config['dataset']['data_dir'])/'single_hh103_d30_train.csv')
df['train_std']=[stats[n]['train_std'] for n in df.device_name]
df['delta_sigma']=(df.label-df['last']).abs()/df.train_std
df['predict_changed']=df.change_probability>.5
# Keep exact Dataset raw-reading label for the 0.25 boundary.
mis=(df.delta_sigma>.25)!=df.true_changed
assert not ((mis & df.has_history)&((df.delta_sigma-.25).abs()>1e-5)).any()
models=['last','B','joint_regression','gated'];labels=['Last','B','Joint regression (no gate)','Joint + gate']
colors=['#75808a','#2671cc','#9a55ad','#e48b27']
for m in models:df[m+'_nse']=((df[m]-df.label)/df.train_std)**2
scores={m:score_predictions(df.assign(prediction=df[m]),stats) for m in models}

def group_metrics(frame,category):
 rows=[]
 for group,g in frame.groupby(category,sort=False,observed=True):
  for m in models:
   rows.append(dict(group=str(group),model=m,n=len(g),nrmse=float(np.sqrt(g[m+'_nse'].mean())),
      raw_rmse=float(np.sqrt(((g[m]-g.label)**2).mean())),raw_mae=float((g[m]-g.label).abs().mean()),
      normalized_sse=float(g[m+'_nse'].sum())))
 return pd.DataFrame(rows)
df['delta_group']=pd.cut(df.delta_sigma,[-np.inf,.1,.25,.5,1,np.inf],labels=['<=0.1 sigma','0.1-0.25','0.25-0.5','0.5-1','>1 sigma']).astype(str)
df.loc[~df.has_history,'delta_group']='No history'
# Force ordering, include zero-point groups in plotting only when present.
order=['<=0.1 sigma','0.1-0.25','0.25-0.5','0.5-1','>1 sigma','No history']
df['delta_group']=pd.Categorical(df.delta_group,categories=order,ordered=True)
df['decision_group']=np.where(~df.has_history,'No history',np.select([
 ~df.true_changed&~df.predict_changed,~df.true_changed&df.predict_changed,
 df.true_changed&~df.predict_changed,df.true_changed&df.predict_changed],
 ['TN: unchanged -> Last','FP: unchanged -> regression','FN: changed -> Last','TP: changed -> regression'],default='invalid'))
delta=group_metrics(df,'delta_group');device=group_metrics(df,'device_name');decisions=group_metrics(df,'decision_group')
for name,t in [('change_groups',delta),('per_device',device),('gate_decisions',decisions)]:t.to_csv(A/(name+'.csv'),index=False)
df.to_csv(A/'aligned_test_predictions.csv.gz',index=False,compression='gzip')
known=df[df.has_history];regbetter=known.joint_regression_nse<known.last_nse
selectedbetter=np.where(known.predict_changed,regbetter,~regbetter)
oracle=np.minimum(known.joint_regression_nse,known.last_nse).sum()+df.loc[~df.has_history,'joint_regression_nse'].sum()
# Oracle is diagnostic only; true-change labels are not labels for which predictor wins.
summary=dict(checkpoint_epoch=1,B_checkpoint_epoch=8,rows=len(df),has_history=len(known),
 fixed_probability_threshold=.5,raw_label_threshold_train_sigma=.25,
 scores={m:{'pooled_nrmse':s['normalized']['pooled_nrmse'],'macro_nrmse':s['normalized']['macro_nrmse'],
 'raw_rmse':s['raw']['rmse'],'raw_mae':s['raw']['mae']} for m,s in scores.items()},
 confusion=dict(tp=int((known.true_changed&known.predict_changed).sum()),tn=int((~known.true_changed&~known.predict_changed).sum()),
 fp=int((~known.true_changed&known.predict_changed).sum()),fn=int((known.true_changed&~known.predict_changed).sum())),
 accuracy=float((known.true_changed==known.predict_changed).mean()),always_unchanged_accuracy=float((~known.true_changed).mean()),
 regression_beats_last_fraction=float(regbetter.mean()),selected_lower_error_fraction=float(selectedbetter.mean()),
 retrospective_oracle_nrmse=float(np.sqrt(oracle/len(df))),
 query_identity_hash=scores['B']['query_identity_hash'],inference_seconds=time.time()-start,
 caveat='Compare deployed best checkpoints: joint chosen by gated source-val RMSE at epoch1, B chosen at epoch8. Does not isolate BCE effect from epoch selection. Oracle uses test labels and is NOT deployable.')
(A/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2),flush=True)

# Overview: overall and raw MAE, identical rows / fixed training scales.
fig,axs=plt.subplots(1,2,figsize=(11,4.3))
for ax,key,title in zip(axs,['pooled_nrmse','raw_mae'],['Test pooled nRMSE (lower is better)','Test MAE in original reading units']):
 vals=[summary['scores'][m][key] for m in models];bars=ax.bar(range(4),vals,color=colors,width=.65)
 ax.set_xticks(range(4),['Last','B','Joint\nno gate','Joint\nwith gate']);ax.set_title(title);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
 for bar,v in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,v,f'{v:.4f}',ha='center',va='bottom')
 ax.set_ylim(0,max(vals)*1.18)
fig.suptitle('hh103 | 62,583 identical forecast queries | B-based gate experiment',fontsize=12)
fig.tight_layout();fig.savefig(A/'01_overall.png');plt.close(fig)

def grouped_plot(table,groups,title,path,short=None):
 fig,ax=plt.subplots(figsize=(12,5));x=np.arange(len(groups));width=.19
 for j,m in enumerate(models):
  vals=[float(table[(table.group==g)&(table.model==m)].nrmse.iloc[0]) for g in groups]
  ax.bar(x+(j-1.5)*width,vals,width,color=colors[j],label=labels[j])
 ticks=[]
 for k,g in enumerate(groups):
  n=int(table[(table.group==g)&(table.model=='last')].n.iloc[0]);ticks.append((short[k] if short else g)+f'\nn={n:,}')
 ax.set_xticks(x,ticks);ax.set_ylabel('Pooled nRMSE');ax.set_title(title);ax.legend(fontsize=9,ncol=2);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
 fig.tight_layout();fig.savefig(A/path);plt.close(fig)
grouped_plot(delta,[g for g in order if g in set(delta.group)],'Error by true change from Last / device training std','02_change_groups.png')
groups=sorted(set(device.group));grouped_plot(device,groups,'Error by device (fixed training std per device)','03_per_device.png',[g.split(':')[1] for g in groups])
groups=['TN: unchanged -> Last','FP: unchanged -> regression','FN: changed -> Last','TP: changed -> regression','No history']
grouped_plot(decisions,groups,'Gate decisions: counts and forecasting error','04_gate_decisions.png',['True unchanged\nchoose Last','True unchanged\nchoose regression','True changed\nchoose Last','True changed\nchoose regression','No history'])

# Select reproducible examples without ranking all examples by apparent improvement.
records=[]
for (sid,name),g in df[df.has_history].groupby(['sample_id','device_name'],sort=True):
 if len(g)<4:continue
 records.append(dict(sample_id=int(sid),device_name=name,n=len(g),max_delta=float(g.delta_sigma.max()),
  mean_delta=float(g.delta_sigma.mean()),wrong_fraction=float((g.true_changed!=g.predict_changed).mean()),
  gated_mse=float(g.gated_nse.mean())))
candidates=pd.DataFrame(records);selected=[]
def choose(kind,subset,field):
 if subset.empty:return
 subset=subset.copy();subset['median_distance']=(subset[field]-subset[field].median()).abs()
 for row in subset.sort_values(['median_distance','sample_id','device_name']).to_dict('records'):
  key=(row['sample_id'],row['device_name'])
  if key not in [(v['sample_id'],v['device_name']) for v in selected]:
   row['kind']=kind;selected.append(row);return
choose('Stable window',candidates[candidates.max_delta<=.25],'mean_delta')
choose('Changing window',candidates[candidates.mean_delta>.5],'mean_delta')
choose('Frequent wrong gate decisions',candidates[candidates.wrong_fraction>=.5],'gated_mse')
choose('LS008 reference',candidates[candidates.device_name=='hh103:LS008'],'mean_delta')
case_data=[]
for j,case in enumerate(selected,1):
 sid=case['sample_id'];name=case['device_name'];g=df[(df.sample_id==sid)&(df.device_name==name)].sort_values(['query_time','query_slot'])
 b=dm.test_dataset[sid];device_id=dm.sensor_vocab[name];anchor=float(b['anchor_time']);mask=b['context_sensor'].numpy()==device_id
 if 'context_slot_mask' in b:mask &= ~b['context_slot_mask'].numpy()
 history_t=b['context_time'].numpy()[mask];history_z=b['context_value'].numpy()[mask,0]
 history_raw=dm.inverse_transform_values(history_z,np.full(len(history_z),device_id))
 # Plot every selected context point, with a detail limit of the most recent hour.
 ht=(history_t-anchor)/60;keep=ht>=-60;history=pd.DataFrame({'minutes':ht[keep],'value':history_raw[keep]})
 history.to_csv(A/f'case_{j}_history.csv',index=False);g.to_csv(A/f'case_{j}_future.csv',index=False)
 fig,(ax,ap)=plt.subplots(2,1,figsize=(12,6.3),gridspec_kw={'height_ratios':[3,1]},sharex=True)
 ax.plot(history.minutes,history.value,'o-',color='#222222',lw=1,ms=2.5,label='Observed history')
 future=(g.query_time-anchor)/60
 ax.plot(future,g.label,'o-',color='black',ms=4,lw=1.8,label='True future',zorder=5)
 for m,l,c in zip(models,labels,colors):ax.plot(future,g[m],'.--',color=c,label=l,lw=1.2,ms=5,alpha=.85)
 ax.axvline(0,color='#222',lw=1);ax.axvspan(0,30,color='#dfe9f3',alpha=.25);ax.set_ylabel('Original reading units')
 ax.set_title(f"{case['kind']} | {name} | sample {sid} | fixed forecast origin")
 ax.legend(ncol=3,fontsize=8);ax.grid(alpha=.15)
 ap.plot(future,g.change_probability,'o-',color=colors[3],ms=4,label='Predicted P(change)')
 ap.scatter(future,g.true_changed.astype(int),marker='x',color='black',s=35,label='True changed (0/1)',zorder=4)
 ap.axhline(.5,color='#666',ls='--',lw=1);ap.axvline(0,color='#222',lw=1);ap.set_ylim(-.12,1.12)
 ap.set_ylabel('Change probability');ap.set_xlabel('Minutes relative to forecast origin');ap.legend(fontsize=8,loc='upper left',ncol=2)
 ax.set_xlim(min(-5,float(history.minutes.min()) if len(history) else -5),30)
 fig.tight_layout();fig.savefig(A/f'05_case_{j}.png');plt.close(fig)
 case_data.append(case)
(A/'selected_cases.json').write_text(json.dumps(dict(rule='At least 4 future points. Stable max delta<=.25; changing mean delta>.5; wrong gate rate>=.5; LS008 reference. Choose closest to median specified measure within each eligible set, tie-break by sample/device; do not connect overlapping forecast windows.',cases=case_data),indent=2)+'\n')
(A/'inference_config.json').write_text(json.dumps(config,indent=2)+'\n')
print('ANALYSIS_DONE',flush=True)
