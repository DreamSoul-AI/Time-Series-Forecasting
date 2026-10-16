from pathlib import Path
from copy import deepcopy
import hashlib,json,yaml
R=Path(__file__).resolve().parents[1]
base=yaml.safe_load((R/'original/B.yml').read_text())
for task in ['gate_only','change_only']:
    cfg=yaml.safe_load((R/'configs'/f'{task}.yml').read_text())
    restored=deepcopy(cfg)
    for key in ['experiment','experiment_note']:restored.pop(key,None)
    restored['experiment_note']=base['experiment_note']
    for key in ['last_strategy','change_gate_probability']:restored['model'].pop(key)
    for key in ['emit_last_change_targets','change_threshold_train_sigma']:restored['query_config'].pop(key)
    restored['loss']=base['loss'];restored['checkpoint']=base['checkpoint']
    assert restored==base,task
    assert cfg['query_config']['change_threshold_train_sigma']==.5
    assert cfg['loss']['reg_weight']==(0. if task=='gate_only' else 1.)
    assert cfg['loss']['binary_weight']==(1. if task=='gate_only' else 0.)
for p in (R/'original/src').rglob('*.py'):
    other=R/'src'/p.relative_to(R/'original/src')
    assert p.read_bytes()==other.read_bytes(),str(other)
result={'status':'passed','original_source_unchanged':True,'B_controls_unchanged':True,'threshold_sigma':.5,
        'files':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['src','configs','tools','tests'] for p in sorted((R/folder).rglob('*')) if p.is_file() and '__pycache__' not in str(p)}}
(R/'checks/config_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print('Config controls and unchanged original model/data code verified.')
