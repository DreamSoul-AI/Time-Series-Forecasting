"""Check exact-Context last against B's exported query set; no model or training."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import train
from casas.last_prediction import query_last
from casas.evaluate import score_predictions,compute_train_device_stats

torch.set_num_threads(2)
cfg=train.prepare_runtime_paths(train.load_config(str(ROOT/'original/base.yml')))
dm=train.create_data_module(cfg);dm.setup()
pred=pd.read_csv('/root/autodl-tmp/hh103_norm_ablation_20261009/output/sample_device/best_model_test_predictions.csv')
names=np.array([n for n,i in sorted(dm.sensor_vocab.items(),key=lambda kv:kv[1])])
lasts=[];labels=[];ids=[];times=[];horizons=[];has=[]
for b in dm.test_dataloader():
    last=query_last(b,len(names));m=b['mask_reg'].bool()
    lasts.append(last.value.squeeze(-1)[m].numpy())
    labels.append(b['target_reg'].squeeze(-1)[m].numpy())
    ids.append(b['query_sensor'][m].numpy())
    times.append(b['query_time'][m].numpy())
    has.append(last.has_history[m].numpy())
id_array=np.concatenate(ids);last=np.concatenate(lasts);y=np.concatenate(labels)
assert len(last)==62583
assert np.array_equal(names[id_array],pred.device_name.values)
np.testing.assert_allclose(np.concatenate(times),pred.query_time.values,rtol=0,atol=1e-6)
raw_y=dm.inverse_transform_values(y,id_array)
np.testing.assert_allclose(raw_y,pred.label.values,rtol=0,atol=1e-4)
frame=pred.copy();frame['prediction']=dm.inverse_transform_values(last,id_array)
frame['error']=frame.prediction-frame.label;frame['abs_error']=frame.error.abs()
ref=Path(cfg['dataset']['data_dir'])/'single_hh103_d30_train.csv'
score=score_predictions(frame,compute_train_device_stats(ref))
score['context_definition']='Actual selected Context; latest timestamp, ties use last position; fallback fixed device train mean'
score['missing_history_queries']=int((~np.concatenate(has)).sum())
out=ROOT/'checks/last_reference.json';out.write_text(json.dumps(score,indent=2)+'\n')
frame.to_csv(ROOT/'checks/last_reference_predictions.csv',index=False)
print(json.dumps({k:score[k] for k in ['normalized','raw','query_identity_hash','missing_history_queries']},indent=2))
