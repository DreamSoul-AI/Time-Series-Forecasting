# -*- coding: utf-8 -*-
"""从 best_model_test_predictions.csv 汇总 pooled / per-device / 分房屋 RMSE。

用法：
  python src/summarize_house_results.py --run-dir output/exp_mah_hh104_2012_20260703/MAH_hh104_direct_score_seed2
"""

import argparse
import json
import os

import numpy as np
import pandas as pd


def rmse(err: pd.Series) -> float:
    return float(np.sqrt(np.mean(np.square(err.to_numpy(dtype=float)))))


def summarize(pred_csv: str) -> dict:
    df = pd.read_csv(pred_csv)
    result = {
        'n_predictions': int(len(df)),
        'pooled_rmse': rmse(df['error']),
        'pooled_mae': float(df['abs_error'].mean()),
    }

    per_dev = (
        df.groupby('device_name')['error']
        .apply(rmse)
        .sort_index()
    )
    result['per_device_rmse'] = {k: round(v, 4) for k, v in per_dev.items()}
    result['per_device_mean_rmse'] = float(per_dev.mean())

    # 多房屋：设备名带 "house:" 前缀时分房屋汇总
    if df['device_name'].str.contains(':').any():
        df['house'] = df['device_name'].str.split(':').str[0]
        by_house = {}
        for house, g in df.groupby('house'):
            hd = g.groupby('device_name')['error'].apply(rmse)
            by_house[house] = {
                'n_predictions': int(len(g)),
                'pooled_rmse': rmse(g['error']),
                'per_device_mean_rmse': float(hd.mean()),
            }
        result['by_house'] = by_house
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True, help='包含 best_model_test_predictions.csv 的目录')
    parser.add_argument('--out', default='', help='输出 json 路径，默认 run-dir 上级的 summary.json')
    args = parser.parse_args()

    pred_csv = os.path.join(args.run_dir, 'best_model_test_predictions.csv')
    result = {'run_dir': os.path.abspath(args.run_dir), 'test': summarize(pred_csv)}

    val_csv = os.path.join(args.run_dir, 'best_model_val_predictions.csv')
    if os.path.exists(val_csv):
        result['val'] = summarize(val_csv)

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.run_dir)), 'summary.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    t = result['test']
    print(f"test pooled RMSE = {t['pooled_rmse']:.4f} | per-device mean = {t['per_device_mean_rmse']:.4f} | n = {t['n_predictions']:,}")
    if 'by_house' in t:
        for house, h in t['by_house'].items():
            print(f"  {house}: pooled {h['pooled_rmse']:.4f} | per-dev mean {h['per_device_mean_rmse']:.4f} | n {h['n_predictions']:,}")
    print(f"written -> {out}")


if __name__ == '__main__':
    main()
