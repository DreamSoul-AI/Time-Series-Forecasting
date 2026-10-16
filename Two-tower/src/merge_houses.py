# -*- coding: utf-8 -*-
"""多房屋训练 CSV 合并：给 d_name 加房屋前缀后纵向拼接。

各 house 已各自完成 80/10/10 时序切分；本脚本对每个 split 分别合并：
  d_name -> "{house}:{d_name}"（如 hh104:LS003），保证不同房屋的同名传感器
  进入不同的 sensor_vocab 条目，per-device 归一化也天然独立。
  house -> "{house}"，供 QueryConfig.group_key 使用，保证采样时 context/query
  只来自同一个 house。

如果多个 house 的时间段重叠，训练配置里应设置：
  query_config:
    group_key: house
否则 CasasDataset 会把合并后的 CSV 当作单一事件流。

用法：
  python src/merge_houses.py \
      --house hh104:data_2012_24LS --house hh105:data_2015_17LS \
      --out-prefix multi_hh104_hh105
"""

import argparse
import csv
import os
import subprocess
import tempfile

import pandas as pd

TWO_TOWER_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(TWO_TOWER_ROOT, 'data')
SPLITS = ('train', 'val', 'test')
TIMESTAMP_CSV_FORMAT = '%Y-%m-%d %H:%M:%S.%f'


def parse_timestamp_column(values):
    try:
        return pd.to_datetime(values, format='mixed')
    except (TypeError, ValueError):
        return pd.to_datetime(values)


def with_house_prefix(sensor_names: pd.Series, house: str) -> pd.Series:
    prefix = f'{house}:'
    names = sensor_names.astype(str)
    return names.where(names.str.startswith(prefix), prefix + names)


def with_house_prefix_value(sensor_name: str, house: str) -> str:
    prefix = f'{house}:'
    sensor_name = str(sensor_name)
    return sensor_name if sensor_name.startswith(prefix) else prefix + sensor_name


def merge_split_streaming(data_dir: str, out_prefix: str, houses: list[tuple[str, str]], split: str):
    """Low-memory merge for large multi-house CSVs.

    The input rows are simple CSVs with ISO-like timestamps, so lexical sort on
    the first column preserves chronological order.
    """
    out_path = os.path.join(data_dir, f'{out_prefix}_{split}.csv')
    fd, unsorted_path = tempfile.mkstemp(prefix=f'.{out_prefix}_{split}.', suffix='.unsorted', dir=data_dir)
    os.close(fd)
    sorted_path = unsorted_path + '.sorted'

    total = 0
    all_devices = {}
    try:
        with open(unsorted_path, 'w', newline='', encoding='utf-8') as out_fh:
            writer = csv.writer(out_fh)
            for house, prefix in houses:
                path = os.path.join(data_dir, f'{prefix}_{split}.csv')
                count = 0
                devices = set()
                with open(path, newline='', encoding='utf-8') as in_fh:
                    reader = csv.DictReader(in_fh)
                    for row in reader:
                        d_name = with_house_prefix_value(row['d_name'], house)
                        writer.writerow([row['ts'], house, d_name, row['d_value']])
                        devices.add(d_name)
                        count += 1
                total += count
                if split == 'train':
                    all_devices[house] = sorted(devices)
                print(f'[{split}] {house}: {count:,} 行 ({path})')

        with open(sorted_path, 'w', encoding='utf-8') as sorted_fh:
            subprocess.run(
                ['sort', '-t,', '-k1,1', '-s', '--buffer-size=64M', unsorted_path],
                check=True,
                stdout=sorted_fh,
            )

        first_ts = last_ts = None
        with open(sorted_path, 'r', encoding='utf-8') as sorted_fh, \
                open(out_path, 'w', newline='', encoding='utf-8') as out_fh:
            out_fh.write('ts,house,d_name,d_value\n')
            for line in sorted_fh:
                if first_ts is None:
                    first_ts = line.split(',', 1)[0]
                last_ts = line.split(',', 1)[0]
                out_fh.write(line)

        span = 'EMPTY' if first_ts is None else f'{first_ts} ~ {last_ts}'
        print(f'[{split}] 合并 -> {out_path} ({total:,} 行, {span})')
        return all_devices
    finally:
        for path in (unsorted_path, sorted_path):
            if os.path.exists(path):
                os.remove(path)


def main():
    parser = argparse.ArgumentParser(description='合并多房屋训练 CSV（d_name 加房屋前缀，保留 house 列）')
    parser.add_argument('--house', action='append', required=True,
                        help='格式 house:csv_prefix，如 hh104:data_2012_24LS，可多次传入')
    parser.add_argument('--out-prefix', required=True, help='输出文件前缀，如 multi_hh104_hh105')
    parser.add_argument('--data-dir', default=DATA_DIR)
    parser.add_argument('--streaming', action='store_true',
                        help='低内存模式：逐行写临时文件并用 sort 按 ts 排序，适合大 CSV')
    args = parser.parse_args()

    houses = []
    for spec in args.house:
        house, prefix = spec.split(':', 1)
        houses.append((house, prefix))

    if args.streaming:
        all_devices = {}
        for split in SPLITS:
            split_devices = merge_split_streaming(args.data_dir, args.out_prefix, houses, split)
            all_devices.update(split_devices)

        print('\n设备清单（train 集，供 config 使用）:')
        for house, devs in all_devices.items():
            print(f'  {house} ({len(devs)}):')
            for d in devs:
                print(f'  - {d}')
        print('\n提示：时间段重叠的 multi-house 训练请在 YAML 里设置 query_config.group_key: house')
        return

    all_devices = {}
    for split in SPLITS:
        parts = []
        for house, prefix in houses:
            path = os.path.join(args.data_dir, f'{prefix}_{split}.csv')
            df = pd.read_csv(path)
            df['house'] = house
            df['d_name'] = with_house_prefix(df['d_name'], house)
            parts.append(df)
            if split == 'train':
                all_devices[house] = sorted(df['d_name'].unique())
            print(f'[{split}] {house}: {len(df):,} 行 ({path})')
        merged = pd.concat(parts, ignore_index=True)
        merged['ts'] = parse_timestamp_column(merged['ts'])
        merged = merged.sort_values('ts', kind='mergesort').reset_index(drop=True)
        preferred = [col for col in ('ts', 'house', 'd_name', 'd_value') if col in merged.columns]
        merged = merged[preferred + [col for col in merged.columns if col not in preferred]]
        out_path = os.path.join(args.data_dir, f'{args.out_prefix}_{split}.csv')
        merged.to_csv(out_path, index=False, date_format=TIMESTAMP_CSV_FORMAT)
        print(f'[{split}] 合并 -> {out_path} ({len(merged):,} 行, '
              f'{merged["ts"].iloc[0]} ~ {merged["ts"].iloc[-1]})')

    print('\n设备清单（train 集，供 config 使用）:')
    for house, devs in all_devices.items():
        print(f'  {house} ({len(devs)}):')
        for d in devs:
            print(f'  - {d}')
    print('\n提示：时间段重叠的 multi-house 训练请在 YAML 里设置 query_config.group_key: house')


if __name__ == '__main__':
    main()
