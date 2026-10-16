from pathlib import Path
from copy import deepcopy
import yaml
R=Path(__file__).resolve().parents[1]
REMOTE=Path('/root/autodl-tmp/hh103_separate_gate_expert_20261011')
base=yaml.safe_load((R/'original/B.yml').read_text())
for task in ['gate_only','change_only']:
    cfg=deepcopy(base)
    cfg['model'].update(last_strategy='classification_gate' if task=='gate_only' else 'none',change_gate_probability=.5)
    cfg['query_config'].update(emit_last_change_targets=True,change_threshold_train_sigma=.5)
    cfg['checkpoint']['dir']=str(REMOTE/'output'/task)
    cfg['loss'].update(binary_weight=1. if task=='gate_only' else 0.,reg_weight=0. if task=='gate_only' else 1.)
    cfg['experiment']={'task':task,'selection_metric':'bce' if task=='gate_only' else 'changed_query_nrmse'}
    cfg['experiment_note']='Independent from-scratch experiment on B. Raw abs(y-last)>0.5*device training std. No-history queries excluded from supervision. BCE-only shared backbone+classifier.' if task=='gate_only' else 'Independent from-scratch B; MSE only on changed queries >0.5 training sigma. Complete Context retained; no residual or classifier. MSE after sample normalization inverse, in fixed training-z units.'
    (R/'configs'/f'{task}.yml').write_text(yaml.safe_dump(cfg,sort_keys=False))
