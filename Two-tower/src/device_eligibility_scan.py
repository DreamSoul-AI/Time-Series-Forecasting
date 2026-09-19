# -*- coding: utf-8 -*-
"""设备性质准入扫描（数据协议 v2，见 RESEARCH_PLAN.md 5.0b）。

对预处理后的全设备事件 CSV（列：ts,d_name,d_func,d_value 或 ts,d_name,d_value）
按纯数据性质判定每个设备的准入级别，不使用任何传感器族名：

QUERY 级（可作预测目标，四条全满足；协议 v2 定稿删除"开关双峰排除"判据）：
  1. 连续数值型：unique 值数 >= --min-nuniq（默认 10）
  2. 事件量 >= --min-events（默认 2000/窗口，保证测试点统计量）
  3. 窗口覆盖：月覆盖 >= 总月数 - --max-missing-months（默认 1）
  4. 自身 context 密度（在事件时刻计算，窗口 --selfctx-window-sec 默认 6h）：
     前窗内同设备事件数中位数 >= --min-median-selfctx（默认 2），
     且零历史占比 <= --max-zero-selfctx（默认 0.20）

开关双峰性（median > mean 且零值占比 > --switch-zero-frac，默认 0.15）仅作报告字段
（is_switch_bimodal），不参与判级；传 --exclude-switch-bimodal 可恢复旧行为做敏感性对照。

CTX 级（只进 context）：数值可编码且事件量 >= --ctx-min-events（默认 500）。
其余 DROP。

用法：
  python src/device_eligibility_scan.py --csv <path> [--json-out <path>] [阈值参数]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def scan(csv_path: str, min_nuniq: int, min_events: int, switch_zero_frac: float,
         max_missing_months: int, ctx_min_events: int,
         selfctx_window_sec: int, min_median_selfctx: int, max_zero_selfctx: float,
         exclude_switch_bimodal: bool = False) -> dict:
    df = pd.read_csv(csv_path)
    df['ts'] = pd.to_datetime(df['ts'])
    df['d_value'] = pd.to_numeric(df['d_value'], errors='coerce')
    df = df.dropna(subset=['d_value']).sort_values('ts')
    months_total = int(df['ts'].dt.to_period('M').nunique())
    has_func = 'd_func' in df.columns
    sec_all = (df['ts'] - df['ts'].min()).dt.total_seconds().to_numpy()
    names_all = df['d_name'].astype(str).to_numpy()

    devices = []
    for d, g in df.groupby('d_name'):
        v = g['d_value'].to_numpy()
        n = int(len(v))
        nuniq = int(len(np.unique(v)))
        zero_frac = float(np.mean(v == 0))
        med, mean = float(np.median(v)), float(v.mean())
        coverage = int(g['ts'].dt.to_period('M').nunique())

        # 自身 context 密度：每个事件时刻，前窗内同设备事件数（不含自身）
        ts_d = sec_all[names_all == str(d)]
        left = np.searchsorted(ts_d, ts_d - selfctx_window_sec, 'left')
        selfctx = np.arange(len(ts_d)) - left
        selfctx_median = float(np.median(selfctx))
        selfctx_zero_frac = float(np.mean(selfctx == 0))

        is_switch_bimodal = med > mean and zero_frac > switch_zero_frac

        reasons = []
        if n < min_events:
            reasons.append(f'events<{min_events}')
        if nuniq < min_nuniq:
            reasons.append(f'nuniq<{min_nuniq}')
        if exclude_switch_bimodal and is_switch_bimodal:
            reasons.append('switch_bimodal')
        if coverage < months_total - max_missing_months:
            reasons.append(f'coverage {coverage}/{months_total}')
        if selfctx_median < min_median_selfctx:
            reasons.append(f'selfctx_median {selfctx_median:.0f}<{min_median_selfctx}')
        if selfctx_zero_frac > max_zero_selfctx:
            reasons.append(f'selfctx_zero {selfctx_zero_frac:.0%}>{max_zero_selfctx:.0%}')

        if not reasons:
            tier = 'QUERY'
        elif nuniq >= 2 and n >= ctx_min_events:
            tier = 'CTX'
        else:
            tier = 'DROP'

        devices.append({
            'd_name': str(d),
            'd_func': str(g['d_func'].iloc[0]) if has_func else None,
            'n_events': n, 'n_unique': nuniq, 'zero_frac': round(zero_frac, 4),
            'median': med, 'mean': round(mean, 3), 'month_coverage': coverage,
            'selfctx_median': selfctx_median,
            'selfctx_zero_frac': round(selfctx_zero_frac, 4),
            'is_switch_bimodal': is_switch_bimodal,
            'tier': tier, 'fail_reasons': reasons,
        })

    devices.sort(key=lambda r: (r['tier'], r['d_name']))
    return {
        'csv': csv_path,
        'months_total': months_total,
        'thresholds': {
            'min_nuniq': min_nuniq, 'min_events': min_events,
            'switch_zero_frac': switch_zero_frac,
            'exclude_switch_bimodal': exclude_switch_bimodal,
            'max_missing_months': max_missing_months,
            'ctx_min_events': ctx_min_events,
            'selfctx_window_sec': selfctx_window_sec,
            'min_median_selfctx': min_median_selfctx,
            'max_zero_selfctx': max_zero_selfctx,
        },
        'query_devices': sorted(r['d_name'] for r in devices if r['tier'] == 'QUERY'),
        'ctx_devices': sorted(r['d_name'] for r in devices if r['tier'] == 'CTX'),
        'devices': devices,
    }


def main():
    p = argparse.ArgumentParser(description='设备性质准入扫描（协议 v2）')
    p.add_argument('--csv', required=True, help='全设备事件 CSV（ts,d_name[,d_func],d_value）')
    p.add_argument('--min-nuniq', type=int, default=10)
    p.add_argument('--min-events', type=int, default=2000)
    p.add_argument('--switch-zero-frac', type=float, default=0.15)
    p.add_argument('--max-missing-months', type=int, default=1)
    p.add_argument('--ctx-min-events', type=int, default=500)
    p.add_argument('--selfctx-window-sec', type=int, default=21600, help='自身密度窗口（秒），默认 6h')
    p.add_argument('--min-median-selfctx', type=int, default=2)
    p.add_argument('--max-zero-selfctx', type=float, default=0.20)
    p.add_argument('--exclude-switch-bimodal', action='store_true',
                   help='恢复旧行为：开关双峰设备排除出 QUERY 级（默认仅报告不排除）')
    p.add_argument('--json-out', default=None, help='结果 JSON 输出路径')
    args = p.parse_args()

    result = scan(args.csv, args.min_nuniq, args.min_events, args.switch_zero_frac,
                  args.max_missing_months, args.ctx_min_events,
                  args.selfctx_window_sec, args.min_median_selfctx, args.max_zero_selfctx,
                  args.exclude_switch_bimodal)

    print(f"months_total={result['months_total']}  thresholds={result['thresholds']}")
    print(f"\n{'dev':10} {'func':12} {'n':>7} {'nuniq':>6} {'zero%':>6} {'med':>7} {'mean':>8} {'cov':>4} "
          f"{'sctx中位':>8} {'sctx零%':>7} {'双峰':>4}  tier  reasons")
    for r in result['devices']:
        func = r['d_func'] or '-'
        print(f"{r['d_name']:10} {func:12} {r['n_events']:>7} {r['n_unique']:>6} "
              f"{r['zero_frac']:>6.2f} {r['median']:>7.0f} {r['mean']:>8.1f} {r['month_coverage']:>4} "
              f"{r['selfctx_median']:>8.0f} {r['selfctx_zero_frac']:>7.1%} {'Y' if r['is_switch_bimodal'] else '-':>4}  "
              f"{r['tier']:5} {';'.join(r['fail_reasons'])}")
    print(f"\nQUERY 级 ({len(result['query_devices'])}): {', '.join(result['query_devices'])}")
    print(f"CTX 级 ({len(result['ctx_devices'])}): {', '.join(result['ctx_devices'])}")

    if args.json_out:
        with open(args.json_out, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n写出 -> {args.json_out}")


if __name__ == '__main__':
    main()
