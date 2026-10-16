from pathlib import Path
from copy import deepcopy
import yaml

ROOT=Path(__file__).resolve().parents[1]
base=yaml.safe_load((ROOT/'original/base.yml').read_text())
for arm, sample in [('no_internal',False), ('sample_device',True)]:
    cfg=deepcopy(base)
    cfg['model']['timemixer_internal_normalization']=False
    cfg['model']['sample_device_normalization']=sample
    cfg['checkpoint']['dir']=str(ROOT/'output'/arm)
    cfg['experiment_note']=(
        'Controlled E3a LOO hh103 from scratch; fixed per-device training calibration and '
        'valid_tokens unchanged. All TimeMixer internal norm/affine/denorm bypassed. '
        + ('Extra context-only sample-device standardization before all model branches; '
           'query-specific inverse before unchanged training loss and exports. '
           'n<2 identity; zero variance center-only; positive std floor 1e-5.' if sample else
           'No additional external sample normalization.')
    )
    (ROOT/'configs'/f'{arm}.yml').write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True))
print('Two configs prepared; training has not started.')
