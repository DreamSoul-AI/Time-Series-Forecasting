"""Derive R1-R5 denoiser configs from B_reference.yml; only checkpoint.dir, last_strategy, note and `denoiser` change."""
from copy import deepcopy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
base = yaml.safe_load((ROOT / 'configs/B_reference.yml').read_text())

COMMON = dict(sigma0=0.5, direct_readout=True, history_flag_embedding=True, train_time_mode='uniform',
              time_dim=64, sampling_steps=10, num_samples=20, sample_chunk_size=4,
              val_sampling_steps=3, val_num_samples=2, val_batch_stride=2, evaluation_seed=20261021,
              loss_space='fixed_train_z', aggregate='mean', intermediate_t=[0.8, 0.9])

ARMS = {
    'R1_last_velocity': dict(x0_mode='last', param='velocity'),
    'R2_last_x1': dict(x0_mode='last', param='x1'),
    'R3_noise_query_velocity': dict(x0_mode='noise_query', param='velocity'),
    'R4_noise_mid_velocity': dict(x0_mode='noise_mid', param='velocity'),
    'R5_last_deterministic': dict(x0_mode='last', param='x1', sigma0=0.0, train_time_mode='zero',
                                  num_samples=1, sampling_steps=1, val_num_samples=1, val_sampling_steps=1,
                                  val_batch_stride=1),
}
NOTES = {
    'R1_last_velocity': 'Query tower as denoiser; x0 = last_c + 0.5 eps; velocity parameterisation.',
    'R2_last_x1': 'Query tower as denoiser; x0 = last_c + 0.5 eps; endpoint (x1) parameterisation (CGFM).',
    'R3_noise_query_velocity': 'Meeting option a: x0 = eps, query embedding at the input; velocity.',
    'R4_noise_mid_velocity': 'Meeting option b: x0 = eps, query embedding injected after each block; velocity.',
    'R5_last_deterministic': 'Deterministic control: same network, x0 = last_c, t = 0, single pass, no noise.',
}

for name, arm in ARMS.items():
    cfg = deepcopy(base)
    cfg['checkpoint']['dir'] = f'/root/autodl-tmp/hh103_query_denoiser_20261101/output/{name}'
    cfg['model']['last_strategy'] = 'none'
    cfg['experiment_note'] = NOTES[name]
    den = dict(COMMON)
    den.update(arm)
    cfg['denoiser'] = den
    (ROOT / 'configs' / f'{name}.yml').write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print('wrote', name)
