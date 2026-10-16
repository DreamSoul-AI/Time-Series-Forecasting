from pathlib import Path
from copy import deepcopy
import yaml,json
R=Path(__file__).resolve().parents[1]
base=yaml.safe_load((R/'original/base.yml').read_text())
for arm in ['classification_gate','last_residual']:
 c=deepcopy(base)
 c['model'].update(last_strategy=arm,change_gate_probability=.5)
 c['query_config'].update(emit_last_change_targets=True,change_threshold_train_sigma=.25)
 c['loss']['binary_weight']=1. if arm=='classification_gate' else 0.
 c['checkpoint']['dir']=str(R/'output'/arm)
 c['experiment_note']=('From scratch on B. Raw abs(y-last)>0.25*device train std labels; all-query MSE + 1 BCE, hard p(change)>0.5 regression otherwise last.' if arm=='classification_gate' else 'From scratch on B. Predict residual; inverse scales by sample std only, no sample mean; add last in fixed train-z units, all-query MSE. Missing last=training mean.')
 (R/'configs'/f'{arm}.yml').write_text(yaml.safe_dump(c,sort_keys=False))
r=json.loads((R/'experiment_record.json').read_text());r.update(status='implementation_and_checks',pending=[],confirmed=r.pop('proposed'))
r['confirmed']['label_units']='raw readings, compared against 0.25 times fixed per-device training std'
(R/'experiment_record.json').write_text(json.dumps(r,indent=2)+'\n')
