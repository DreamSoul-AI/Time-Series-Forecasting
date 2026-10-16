"""Stream aligned source-validation exports; no model inference or GPU needed."""
from pathlib import Path
from collections import defaultdict
import json,hashlib,time,math,csv
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
OLD=Path('/root/autodl-tmp/hh103_per_device_train_norm_20261003/analysis/val_common_scale_epoch6_20261004')
last_report=json.loads((OLD/'last_comparison.json').read_text());stats=last_report['scores']['last_device_train_mean_fallback']['per_device']
h=hashlib.sha256()
with Path(last_report['reference_train']).open('rb') as f:
 for block in iter(lambda:f.read(1048576),b''):h.update(block)
assert h.hexdigest()==last_report['reference_train_sha256']
last=np.load(OLD/'last_val_predictions.npz');lp=last['prediction'];missing=last['missing_context']
paths={'B':Path('/root/autodl-tmp/hh103_norm_ablation_20261009/output/sample_device/best_model_val_predictions.csv'),
 'classification_gate':R/'output/classification_gate/best_model_val_predictions.csv',
 'last_residual':R/'output/last_residual/best_model_val_predictions.csv',
 'alignment_reference':OLD/'current_epoch6_val_predictions.csv'}
cols=['device_name','query_time','horizon_sec','label','prediction']
readers={k:iter(pd.read_csv(p,usecols=cols,chunksize=100000)) for k,p in paths.items()}
acc=defaultdict(lambda:defaultdict(lambda:dict(n=0,sse=0.,nse=0.,ae=0.,missing_history=0)))
perdev=defaultdict(lambda:defaultdict(lambda:dict(n=0,nse=0.)))
cursor=0;start=time.time();max_label_diff=0.;identity=hashlib.sha256()
while True:
 chunks={k:next(v,None) for k,v in readers.items()}
 if chunks['B'] is None:
  assert all(v is None for v in chunks.values());break
 b=chunks['B'];n=len(b);assert all(c is not None and len(c)==n for c in chunks.values())
 for name,c in chunks.items():
  assert np.array_equal(c.device_name.values,b.device_name.values),name
  for field in ['query_time','horizon_sec']:np.testing.assert_allclose(c[field],b[field],rtol=0,atol=1.1e-6)
  diff=float(np.abs(c.label.values-b.label.values).max());max_label_diff=max(max_label_diff,diff);assert diff<1e-4
 identity.update(pd.util.hash_pandas_object(b[['device_name','query_time','horizon_sec']],index=False).values.tobytes())
 names=b.device_name.values;houses=b.device_name.str.split(':').str[0].values;y=b.label.values
 std=b.device_name.map({k:v['train_std'] for k,v in stats.items()}).values;assert np.isfinite(std).all() and (std>0).all()
 preds={k:c.prediction.values for k,c in chunks.items() if k!='alignment_reference'};preds['last']=lp[cursor:cursor+n]
 for model,p in preds.items():
  error=p-y;nse=(error/std)**2
  for house in ['overall']+sorted(set(houses)):
   m=np.ones(n,dtype=bool) if house=='overall' else houses==house;a=acc[house][model]
   a['n']+=int(m.sum());a['sse']+=float(np.square(error[m]).sum());a['nse']+=float(nse[m].sum());a['ae']+=float(np.abs(error[m]).sum());a['missing_history']+=int(missing[cursor:cursor+n][m].sum())
  for device in set(names):
   m=names==device;a=perdev[device][model];a['n']+=int(m.sum());a['nse']+=float(nse[m].sum())
 cursor+=n
 if cursor%500000==0:print('ROWS',cursor,'SECONDS',round(time.time()-start,1),flush=True)
assert cursor==2784118==len(lp)
assert set(acc)=={'overall','hh101','hh102','hh104','hh105','hh106'}
results={}
for house,vals in acc.items():
 results[house]={}
 for model,v in vals.items():
  ds=[math.sqrt(d[model]['nse']/d[model]['n']) for device,d in perdev.items() if house=='overall' or device.split(':')[0]==house]
  results[house][model]=dict(num_queries=v['n'],num_devices=len(ds),pooled_nrmse=math.sqrt(v['nse']/v['n']),
    macro_device_nrmse=sum(ds)/len(ds),raw_rmse=math.sqrt(v['sse']/v['n']),raw_mae=v['ae']/v['n'],missing_history_queries=v['missing_history'])
expected={'B':1.0374482843301946,'classification_gate':1.204099771376444,'last_residual':1.164871688893488,'last':1.3624903757628832}
for model,v in expected.items():assert abs(results['overall'][model]['pooled_nrmse']-v)<1e-5,(model,results['overall'][model],v)
result=dict(split='five source-house validation, excludes hh103',checkpoint_epochs={'B':8,'classification_gate':1,'last_residual':11},
 definition='RMSE of (raw prediction - raw target)/device training std, pooled over queries within each house; Last uses exact selected Context and training-mean fallback.',
 num_queries=cursor,alignment='All four CSVs aligned row-by-row on device/query-time/horizon and labels; cached Last follows aligned reference CSV.',
 max_label_difference=max_label_diff,query_order_fingerprint=identity.hexdigest(),reference_train_sha256=h.hexdigest(),results=results,
 per_device={device:{model:dict(num_queries=v['n'],nrmse=math.sqrt(v['nse']/v['n'])) for model,v in vals.items()} for device,vals in perdev.items()})
(OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
rows=[dict(house=house,model=model,**v) for house,vals in results.items() for model,v in vals.items()]
with (OUT/'by_house.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(results,indent=2),flush=True)
print('DONE',round(time.time()-start,1),flush=True)
