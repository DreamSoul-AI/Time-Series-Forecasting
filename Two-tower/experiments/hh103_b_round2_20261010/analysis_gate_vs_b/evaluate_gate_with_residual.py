"""Replay the old frozen 0.25-sigma classifier using residual epoch 11 outputs.

No training/inference/threshold selection. Predictions are in original units;
the residual forecast already includes Last and must not add it a second time.
"""
from pathlib import Path
from collections import defaultdict
from itertools import zip_longest
import csv,gzip,json,math,hashlib
R=Path(__file__).resolve().parent
gate_file=R/'aligned_test_predictions.csv.gz'
residual_file=R.parent/'output/last_residual/best_model_test_predictions.csv'
old=json.loads((R/'B_with_frozen_gate_results.json').read_text())
residual_score=json.loads((R.parent/'output/last_residual/offline_score.json').read_text())
agg=defaultdict(lambda:defaultdict(lambda:dict(n=0,sse=0.,nse=0.,ae=0.)))
counts=dict(total=0,select_last=0,select_residual_changed=0,select_residual_no_history=0)
with gzip.open(gate_file,'rt',newline='') as gf,residual_file.open(newline='') as rf,gzip.open(R/'residual_with_frozen_gate_predictions.csv.gz','wt',newline='') as out:
    writer=csv.DictWriter(out,fieldnames=['sample_id','query_slot','device_name','query_time','horizon_sec','label','has_history','change_probability','train_std','last','residual','prediction','selected_expert'])
    writer.writeheader()
    for i,(g,r) in enumerate(zip_longest(csv.DictReader(gf),csv.DictReader(rf))):
        assert g is not None and r is not None,'Different row counts'
        assert int(r['index'])==i
        assert g['device_name']==r['device_name'] and g['device_id']==r['device_id']
        for key in ['query_time','horizon_sec','label']:
            assert math.isclose(float(g[key]),float(r[key]),rel_tol=0.,abs_tol=2e-6),(i,key)
        known=g['has_history']=='True';changed=float(g['change_probability'])>.5
        assert changed==(g['predict_changed']=='True')
        use_model=not known or changed
        y=float(g['label']);std=float(g['train_std']);assert std>0
        values={m:float(g[m]) for m in ['last','B','gated']}
        values['B_with_frozen_gate']=values['B'] if use_model else values['last']
        values['residual']=float(r['prediction'])
        values['residual_with_frozen_gate']=values['residual'] if use_model else values['last']
        counts['total']+=1
        counts['select_residual_no_history' if not known else 'select_residual_changed' if changed else 'select_last']+=1
        selection='no_history' if not known else 'predict_changed' if changed else 'predict_unchanged'
        for group in ['overall','device:'+g['device_name'],'delta:'+g['delta_group'],'decision:'+g['decision_group'],'selection:'+selection]:
            for model,pred in values.items():
                a=agg[group][model];err=pred-y;a['n']+=1;a['sse']+=err*err;a['nse']+=(err/std)**2;a['ae']+=abs(err)
        writer.writerow({**{k:g[k] for k in ['sample_id','query_slot','device_name','query_time','horizon_sec','label','has_history','change_probability','train_std','last']},'residual':values['residual'],'prediction':values['residual_with_frozen_gate'],'selected_expert':'residual' if use_model else 'last'})
assert counts==dict(total=62583,select_last=29965,select_residual_changed=30070,select_residual_no_history=2548)
scores={group:{m:dict(n=a['n'],normalized_mse=a['nse']/a['n'],pooled_nrmse=math.sqrt(a['nse']/a['n']),raw_mse=a['sse']/a['n'],raw_rmse=math.sqrt(a['sse']/a['n']),raw_mae=a['ae']/a['n']) for m,a in vals.items()} for group,vals in agg.items()}
for m in scores['overall']:
    dev=[v[m]['pooled_nrmse'] for k,v in scores.items() if k.startswith('device:')]
    scores['overall'][m]['macro_nrmse']=sum(dev)/len(dev)
    if m in old['scores']['overall']:
        for metric in ['pooled_nrmse','macro_nrmse','raw_rmse','raw_mae']:
            assert math.isclose(scores['overall'][m][metric],old['scores']['overall'][m][metric],rel_tol=2e-6,abs_tol=1e-6)
assert math.isclose(scores['overall']['residual']['pooled_nrmse'],residual_score['normalized']['pooled_nrmse'],rel_tol=2e-6)
assert math.isclose(scores['overall']['residual']['raw_rmse'],residual_score['raw']['rmse'],rel_tol=2e-6)
combined=scores['overall']['residual_with_frozen_gate']
result=dict(definition='Frozen old joint epoch1 classifier (trained at 0.25 training sigma); P(change)>0.5 selects residual epoch11 FINAL forecast, otherwise Last. No-history selects residual. No retraining or test-based threshold tuning.',
            inputs={str(p.relative_to(R.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [gate_file,residual_file]},selection_counts=counts,scores=scores,
            relative_nrmse_improvement_percent={m:100*(1-combined['pooled_nrmse']/scores['overall'][m]['pooled_nrmse']) for m in ['last','residual','B_with_frozen_gate','gated']})
(R/'residual_with_frozen_gate_results.json').write_text(json.dumps(result,indent=2)+'\n')
with (R/'residual_with_frozen_gate_groups.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['group','model','n','normalized_mse','pooled_nrmse','raw_mse','raw_rmse','raw_mae']);w.writeheader()
    for group,vals in scores.items():
        for m,v in vals.items():w.writerow(dict(group=group,model=m,**{k:v[k] for k in w.fieldnames if k not in ['group','model']}))
print(json.dumps({'selection_counts':counts,'scores':scores['overall'],'relative_nrmse_improvement_percent':result['relative_nrmse_improvement_percent']},indent=2))
for k,v in scores.items():
    if k.startswith('selection:') or k.startswith('delta:'):
        print(k,{m:round(v[m]['pooled_nrmse'],6) for m in ['last','residual','residual_with_frozen_gate']})
