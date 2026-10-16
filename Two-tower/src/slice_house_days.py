"""按时间截短房屋切分 CSV（导师 9/8：房屋、设备要多，时间可以短）。

对 {prefix}_{train,val,test}.csv 各自只保留 N 天（val/test 用独立天数），
写到 out-dir 下同名文件。保留全部设备，不改列格式（ts,d_name,d_value 或带 house 列）。

--train-take 决定 train 保留哪一段：
  first：从 train 首事件起算 N 天（旧行为；全年 train 为 2012-07 起，与 2013 年的 val/test 相隔约 10 个月）。
  last ：取 train 末尾 N 天，紧邻 val 起点（2026-09-24 起的正式协议，见 EXPERIMENT_LOG §四·L）。
val/test 始终取各自开头 E 天，因此 test 查询集与旧切片逐位相同。

用法：
  python src/slice_house_days.py --splits-dir /root/autodl-tmp/.../splits \
      --prefix hh102_20120720_20130725_24LS --train-days 30 --eval-days 4 \
      --train-take last --out-dir /root/autodl-tmp/.../splits_d30_tail
可重复 --prefix 一次切多个房屋。
"""

import argparse
import os

import pandas as pd

TIMESTAMP_CSV_FORMAT = '%Y-%m-%d %H:%M:%S.%f'


def slice_split(src: str, dst: str, days: float, take: str = 'first') -> tuple[int, int, int]:
    df = pd.read_csv(src)
    ts = pd.to_datetime(df['ts'], format='mixed')
    if take == 'first':
        cutoff = ts.iloc[0] + pd.Timedelta(days=days)
        mask = ts <= cutoff
    elif take == 'last':
        cutoff = ts.iloc[-1] - pd.Timedelta(days=days)
        mask = ts > cutoff
    else:
        raise ValueError(f'unsupported take={take!r}; expected first|last')
    keep = df[mask].copy()
    keep['ts'] = ts[mask].dt.strftime(TIMESTAMP_CSV_FORMAT)
    keep.to_csv(dst, index=False)
    return len(df), len(keep), keep['d_name'].nunique()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--splits-dir', required=True)
    ap.add_argument('--prefix', action='append', required=True)
    ap.add_argument('--train-days', type=float, default=30)
    ap.add_argument('--eval-days', type=float, default=4, help='val 与 test 各自保留的天数')
    ap.add_argument('--train-take', choices=('first', 'last'), default='first',
                    help='train 取开头（first，旧行为）还是末尾（last，紧邻 val）N 天')
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for prefix in args.prefix:
        for split, days, take in (
            ('train', args.train_days, args.train_take),
            ('val', args.eval_days, 'first'),
            ('test', args.eval_days, 'first'),
        ):
            src = os.path.join(args.splits_dir, f'{prefix}_{split}.csv')
            dst = os.path.join(args.out_dir, f'{prefix}_{split}.csv')
            n0, n1, ndev = slice_split(src, dst, days, take)
            print(f'{prefix} {split:<5} {days:>5g}d {take:<5}: {n0:>8,} -> {n1:>7,} 行, {ndev} 设备')


if __name__ == '__main__':
    main()
