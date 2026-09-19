#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path('/root/Smart-Home-Assistant-pushu/Two-tower')
DATA_DIR = Path('/root/autodl-tmp/casas_hh_ls_20120720_20130725/splits')
REPORT = ROOT / 'JOINT_HH101_105_TIME_SUMMARY_20260708.md'
RUNS = [
    {
        'model': 'MAHV',
        'config': ROOT / 'config_joint_hh101_105_mahv_m2m_cap4_time_seed2.yml',
        'run_dir': ROOT / 'output/exp_joint_hh101_105_m2m_mahv_cap4_time_20120720_20130725/joint_hh101_105_time_MAHV_cap4_seed2',
        'log': ROOT / 'output/exp_joint_hh101_105_m2m_mahv_cap4_time_20120720_20130725/logs/joint_hh101_105_time_MAHV_cap4_seed2.log',
    },
    {
        'model': 'E3a',
        'config': ROOT / 'config_joint_hh101_105_e3a_m2m_cap4_time_seed2.yml',
        'run_dir': ROOT / 'output/exp_joint_hh101_105_m2m_e3a_cap4_time_20120720_20130725/joint_hh101_105_time_E3a_cap4_seed2',
        'log': ROOT / 'output/exp_joint_hh101_105_m2m_e3a_cap4_time_20120720_20130725/logs/joint_hh101_105_time_E3a_cap4_seed2.log',
    },
]


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding='utf-8'))


def build_train_stats(cfg: dict) -> pd.Series:
    pieces = []
    for spec in cfg['dataset']['house_csvs']:
        house = str(spec['house'])
        prefix = str(spec['prefix'])
        filename = spec.get('train_csv', f'{prefix}_train.csv')
        df = pd.read_csv(DATA_DIR / filename, usecols=['d_name', 'd_value'])
        names = df['d_name'].astype(str)
        hp = f'{house}:'
        df['device_name'] = names.where(names.str.startswith(hp), hp + names)
        pieces.append(df[['device_name', 'd_value']])
    train = pd.concat(pieces, ignore_index=True)
    std = train.groupby('device_name')['d_value'].std(ddof=0).replace(0, 1.0)
    return std


def prediction_metrics(pred_csv: Path, train_std: pd.Series) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rows = []
    per_house = {}
    per_device = {}
    total_n = 0
    total_ne2 = 0.0
    total_nae = 0.0
    total_e2 = 0.0
    total_ae = 0.0

    for chunk in pd.read_csv(pred_csv, usecols=['device_name', 'label', 'prediction'], chunksize=500_000):
        std = chunk['device_name'].map(train_std).astype(float)
        err = (chunk['prediction'] - chunk['label']).astype(float)
        ne = err / std
        house = chunk['device_name'].astype(str).str.split(':', n=1).str[0]

        total_n += len(chunk)
        total_ne2 += float((ne * ne).sum())
        total_nae += float(ne.abs().sum())
        total_e2 += float((err * err).sum())
        total_ae += float(err.abs().sum())

        tmp = pd.DataFrame({
            'house': house,
            'device_name': chunk['device_name'].astype(str),
            'e2': err * err,
            'ae': err.abs(),
            'ne2': ne * ne,
            'nae': ne.abs(),
        })
        for h, g in tmp.groupby('house'):
            acc = per_house.setdefault(h, {'n': 0, 'e2': 0.0, 'ae': 0.0, 'ne2': 0.0, 'nae': 0.0})
            acc['n'] += int(len(g)); acc['e2'] += float(g['e2'].sum()); acc['ae'] += float(g['ae'].sum()); acc['ne2'] += float(g['ne2'].sum()); acc['nae'] += float(g['nae'].sum())
        for d, g in tmp.groupby('device_name'):
            acc = per_device.setdefault(d, {'n': 0, 'e2': 0.0, 'ae': 0.0, 'ne2': 0.0, 'nae': 0.0})
            acc['n'] += int(len(g)); acc['e2'] += float(g['e2'].sum()); acc['ae'] += float(g['ae'].sum()); acc['ne2'] += float(g['ne2'].sum()); acc['nae'] += float(g['nae'].sum())

    def finalize(acc: dict) -> dict:
        n = max(int(acc['n']), 1)
        return {
            'n': int(acc['n']),
            'raw_rmse': math.sqrt(acc['e2'] / n),
            'raw_mae': acc['ae'] / n,
            'norm_rmse': math.sqrt(acc['ne2'] / n),
            'norm_mae': acc['nae'] / n,
        }

    overall = finalize({'n': total_n, 'e2': total_e2, 'ae': total_ae, 'ne2': total_ne2, 'nae': total_nae})
    house_df = pd.DataFrame([{'house': k, **finalize(v)} for k, v in sorted(per_house.items())])
    device_df = pd.DataFrame([{'device_name': k, **finalize(v)} for k, v in sorted(per_device.items())])
    return overall, house_df, device_df




def fmt_value(value, floatfmt='.4f') -> str:
    if pd.isna(value):
        return ''
    if isinstance(value, float):
        return format(value, floatfmt)
    return str(value)


def df_to_md(df: pd.DataFrame, floatfmt='.4f') -> str:
    cols = list(df.columns)
    rows = []
    rows.append('| ' + ' | '.join(cols) + ' |')
    rows.append('| ' + ' | '.join(['---'] * len(cols)) + ' |')
    for _, row in df.iterrows():
        rows.append('| ' + ' | '.join(fmt_value(row[col], floatfmt) for col in cols) + ' |')
    return '\n'.join(rows)

def wait_until_complete() -> None:
    required = []
    for run in RUNS:
        required.extend([
            run['run_dir'] / 'training_summary.json',
            run['run_dir'] / 'best_model_test_predictions.csv',
        ])
    while True:
        missing = [p for p in required if not p.exists()]
        if not missing:
            return
        time.sleep(60)


def read_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def main() -> None:
    wait_until_complete()
    generated_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    result_rows = []
    house_tables = {}
    device_tables = {}

    base_cfg = load_yaml(RUNS[0]['config'])
    train_std = build_train_stats(base_cfg)

    for run in RUNS:
        summary = read_summary(run['run_dir'] / 'training_summary.json')
        overall, house_df, device_df = prediction_metrics(run['run_dir'] / 'best_model_test_predictions.csv', train_std)
        result_rows.append({
            'model': run['model'],
            'status': summary.get('status'),
            'epochs': summary.get('epochs_completed'),
            'best_epoch': summary.get('best_val_rmse_epoch'),
            'best_val_rmse': summary.get('best_val_rmse'),
            'final_val_rmse': summary.get('final_val_rmse'),
            'test_norm_rmse': overall['norm_rmse'],
            'test_norm_mae': overall['norm_mae'],
            'test_raw_rmse': overall['raw_rmse'],
            'n_test': overall['n'],
        })
        house_tables[run['model']] = house_df
        device_tables[run['model']] = device_df

    result_df = pd.DataFrame(result_rows).sort_values('model')
    lines = []
    lines.append('# Joint hh101-hh105 Time M2M Summary')
    lines.append('')
    lines.append(f'Generated: {generated_at} CST')
    lines.append('')
    lines.append('## Setup')
    lines.append('')
    lines.append('- Houses: hh101, hh102, hh103, hh104, hh105')
    lines.append('- Task: joint multi-house training, per-sample single-house M2M prediction')
    lines.append('- Model comparison: E3a vs MAHV')
    lines.append('- Protocol: 6h history -> 30min future, query_per_device_cap=4, event_order=time, seed=2')
    lines.append('- Device criterion: all_splits_present LS devices, 84 selected query/context sensors')
    lines.append('- Output metric below: pooled normalized test RMSE from best checkpoint predictions')
    lines.append('')
    lines.append('## Overall')
    lines.append('')
    lines.append(df_to_md(result_df, floatfmt='.4f'))
    lines.append('')

    if len(result_df) >= 2:
        winner = result_df.loc[result_df['test_norm_rmse'].idxmin()]
        lines.append(f"Best pooled normalized test RMSE: **{winner['model']}** ({winner['test_norm_rmse']:.4f}).")
        lines.append('')

    lines.append('## Per-House Test Normalized RMSE')
    lines.append('')
    merged = None
    for model, df in house_tables.items():
        cur = df[['house', 'norm_rmse', 'raw_rmse', 'n']].rename(columns={
            'norm_rmse': f'{model}_norm_rmse',
            'raw_rmse': f'{model}_raw_rmse',
            'n': f'{model}_n',
        })
        merged = cur if merged is None else merged.merge(cur, on='house', how='outer')
    if merged is not None:
        lines.append(df_to_md(merged.sort_values('house'), floatfmt='.4f'))
        lines.append('')

    lines.append('## Top Per-Device Gaps')
    lines.append('')
    if set(device_tables) >= {'E3a', 'MAHV'}:
        e = device_tables['E3a'][['device_name', 'norm_rmse']].rename(columns={'norm_rmse': 'E3a_norm_rmse'})
        m = device_tables['MAHV'][['device_name', 'norm_rmse']].rename(columns={'norm_rmse': 'MAHV_norm_rmse'})
        d = e.merge(m, on='device_name', how='inner')
        d['MAHV_minus_E3a'] = d['MAHV_norm_rmse'] - d['E3a_norm_rmse']
        lines.append('Positive gap means E3a is better; negative gap means MAHV is better.')
        lines.append('')
        lines.append(df_to_md(d.reindex(d['MAHV_minus_E3a'].abs().sort_values(ascending=False).index).head(20), floatfmt='.4f'))
        lines.append('')

    lines.append('## Files')
    lines.append('')
    for run in RUNS:
        lines.append(f"- {run['model']} run: `{run['run_dir']}`")
        lines.append(f"- {run['model']} log: `{run['log']}`")
    lines.append('')
    REPORT.write_text('\n'.join(lines), encoding='utf-8')
    print(REPORT)


if __name__ == '__main__':
    main()
