# -*- coding: utf-8 -*-
"""hh10x 房屋数据预处理：复刻 hh105 的四步流水线。

hh105 现有训练 CSV（data_2015_17LS_*.csv）的生成链路为：
  Step1  raw txt -> 5 列 preprocessed（清洗规则 = src/dataset/preprocess.py 的 data_wash_dict）
  Step2  筛设备（默认 LS，去低频）、只留 ts,d_name,d_value 三列、按 ts 排序
  Step3  按事件条数 80/10/10 时序切分
  Step4  写 Two-tower/data/{prefix}_{train,val,test}.csv

本脚本对新 house 复刻同一流程。支持两类 raw：
  - downloader: 单 tab 分隔，列为 ts,d_name,d_value,family,message
  - old_zip: 旧版 CASAS zip，列为 ts,d_name,Ignore,Ignore,d_value,message
两类 raw 都可能带微秒；默认保留原始 timestamp 精度。

用法：
  python src/prep_house.py --house hh104 \
      --raw /root/autodl-tmp/casas_hh_raw/hh104.20120101-20121231_20260703.031728.txt \
      --min-events 5000

  python src/prep_house.py --house hh105 --raw /tmp/hh105_old.zip \
      --raw-format old_zip --start-date 2012-07-20 --end-date 2013-07-25
"""

import argparse
import importlib.util
import os
import zipfile

import pandas as pd

TWO_TOWER_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMESTAMP_CSV_FORMAT = '%Y-%m-%d %H:%M:%S.%f'


def _resolve_project_root() -> str:
    """serverC 副本不在主仓库目录下时，按候选路径找到含 src/dataset/preprocess.py 的项目根。"""
    candidates = [
        os.environ.get('SMART_HOME_PROJECT_ROOT', ''),
        os.path.dirname(TWO_TOWER_ROOT),
        '/root/Smart-Home-Assistant-pushu',
    ]
    for root in candidates:
        if root and os.path.exists(os.path.join(root, 'src', 'dataset', 'preprocess.py')):
            return root
    raise FileNotFoundError('找不到 src/dataset/preprocess.py，请设置 SMART_HOME_PROJECT_ROOT')


PROJECT_ROOT = _resolve_project_root()

# 直接按文件加载 preprocess.py，绕开 src/dataset/__init__.py 的额外依赖（datasets 库）
_spec = importlib.util.spec_from_file_location(
    'hh_preprocess', os.path.join(PROJECT_ROOT, 'src', 'dataset', 'preprocess.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
DataframeWasher = _mod.DataframeWasher
data_wash_dict = _mod.data_wash_dict

# 与 preprocess.py process_env 中一致的前缀 -> 元数据映射
SENSOR_TRANS_DICT = {
    'D0': {'d_type': 'sensor', 'd_func': 'door'},
    'LS': {'d_type': 'sensor', 'd_func': 'light'},
    'M0': {'d_type': 'sensor', 'd_func': 'motion'},
    'MA': {'d_type': 'sensor', 'd_func': 'ambient'},
    'T0': {'d_type': 'sensor', 'd_func': 'temperature'},
    'T1': {'d_type': 'sensor', 'd_func': 'temperature'},
    'L0': {'d_type': 'sensor', 'd_func': 'lamp'},
    'BATP': {'d_type': 'sensor', 'd_func': 'battery'},
    'Bu': {'d_type': 'controller', 'd_func': 'button'},
}


def resolve_zip_member(zip_path: str, raw_member: str | None = None) -> str:
    if raw_member:
        return raw_member

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
    candidates = [
        name for name in names
        if name.lower().endswith('rawdata.txt') and not name.endswith('/')
    ]
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        return sorted(candidates)[0]
    raise ValueError(f"zip 中找不到 rawdata.txt: {zip_path}")


def first_raw_line(raw_path: str, raw_member: str | None = None) -> str:
    if raw_path.lower().endswith('.zip'):
        member = resolve_zip_member(raw_path, raw_member)
        with zipfile.ZipFile(raw_path) as zf, zf.open(member) as fh:
            for raw in fh:
                line = raw.decode('utf-8', errors='replace').strip()
                if line:
                    return line
    else:
        with open(raw_path, 'r', encoding='utf-8', errors='replace') as fh:
            for raw in fh:
                line = raw.strip()
                if line:
                    return line
    raise ValueError(f"raw 文件为空: {raw_path}")


def infer_raw_format(raw_path: str, raw_member: str | None = None) -> str:
    if raw_path.lower().endswith('.zip'):
        return 'old_zip'

    fields = first_raw_line(raw_path, raw_member).split('	')
    if len(fields) >= 6 and fields[2] == 'Ignore' and fields[3] == 'Ignore':
        return 'old_zip'
    return 'downloader'


def read_raw_table(raw_path: str, raw_format: str, raw_member: str | None = None) -> pd.DataFrame:
    if raw_format == 'auto':
        raw_format = infer_raw_format(raw_path, raw_member)
    if raw_format not in {'downloader', 'old_zip'}:
        raise ValueError(f"不支持的 raw_format: {raw_format}")

    print(f"[Step1] raw_format={raw_format}")
    if raw_path.lower().endswith('.zip'):
        member = resolve_zip_member(raw_path, raw_member)
        print(f"[Step1] zip member: {member}")
        with zipfile.ZipFile(raw_path) as zf, zf.open(member) as fh:
            raw = pd.read_csv(fh, sep='	', header=None, dtype=object, engine='c')
    else:
        raw = pd.read_csv(raw_path, sep='	', header=None, dtype=object, engine='c')

    if raw_format == 'old_zip':
        if raw.shape[1] < 5:
            raise ValueError(f"old_zip raw 至少需要 5 列，实际 {raw.shape[1]} 列")
        df = raw.iloc[:, [0, 1, 4]].copy()
    else:
        if raw.shape[1] < 3:
            raise ValueError(f"downloader raw 至少需要 3 列，实际 {raw.shape[1]} 列")
        df = raw.iloc[:, [0, 1, 2]].copy()
    df.columns = ['ts', 'd_name', 'd_value']
    return df


def apply_date_window(
    df: pd.DataFrame,
    start_date: str | None,
    end_date: str | None,
) -> pd.DataFrame:
    if not start_date and not end_date:
        return df

    before = len(df)
    mask = pd.Series(True, index=df.index)
    if start_date:
        start_ts = pd.to_datetime(start_date)
        mask &= df['ts'] >= start_ts
    if end_date:
        end_ts = pd.to_datetime(end_date)
        if len(end_date) == 10:
            end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
        mask &= df['ts'] <= end_ts
    out = df[mask].copy()
    print(f"[Step1] 日期窗过滤: {before:,} -> {len(out):,} 行 ({start_date or '-inf'} ~ {end_date or '+inf'})")
    return out


def map_device_meta(name: str):
    for key, meta in SENSOR_TRANS_DICT.items():
        if key in name:
            return meta['d_type'], meta['d_func']
    return 'unknown', 'unknown'


def step1_raw_to_preprocessed(
    raw_path: str,
    out_dir: str,
    raw_format: str = 'auto',
    raw_member: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    timestamp_rounding: str = 'none',
) -> pd.DataFrame:
    """读 raw，复用 hh105 同款清洗，输出 5 列 preprocessed。"""
    print(f"[Step1] 读取 raw: {raw_path}")
    df = read_raw_table(raw_path, raw_format, raw_member)
    print(f"[Step1] 原始行数: {len(df):,}")
    df['_raw_order'] = range(len(df))

    try:
        df['ts'] = pd.to_datetime(df['ts'], errors='coerce', format='mixed')
    except TypeError:
        df['ts'] = pd.to_datetime(df['ts'], errors='coerce')
    bad_ts = int(df['ts'].isna().sum())
    if bad_ts:
        print(f"[Step1] 丢弃无法解析 ts 的行: {bad_ts:,}")
        df = df.dropna(subset=['ts'])

    if timestamp_rounding == 'floor':
        df['ts'] = df['ts'].dt.floor('s')
    elif timestamp_rounding == 'round':
        df['ts'] = df['ts'].dt.round('s')
    elif timestamp_rounding == 'none':
        pass
    else:
        raise ValueError(f"不支持的 timestamp_rounding: {timestamp_rounding}")

    df = apply_date_window(df, start_date, end_date)

    # 复用 hh105 的清洗规则（ON/OFF->1/0、去 ZB/HOME、Button 处理、去非数值、转 float）
    washer = DataframeWasher(data_wash_dict)
    df = washer.wash(df)
    print(f"[Step1] 清洗后行数: {len(df):,}")

    # 补 d_type / d_func（与 process_env 的前缀映射一致）
    meta = {name: map_device_meta(name) for name in df['d_name'].unique()}
    df['d_type'] = df['d_name'].map(lambda n: meta[n][0])
    df['d_func'] = df['d_name'].map(lambda n: meta[n][1])
    df = (
        df[['ts', 'd_name', 'd_type', 'd_func', 'd_value', '_raw_order']]
        .sort_values(['ts', '_raw_order'], kind='mergesort')
        .drop(columns=['_raw_order'])
        .reset_index(drop=True)
    )

    # 输出目录结构对齐 hh105：all/ year/ year/device/ env.csv
    all_dir = os.path.join(out_dir, 'all')
    year_dir = os.path.join(out_dir, 'year')
    device_dir = os.path.join(year_dir, 'device')
    for d in (all_dir, year_dir, device_dir):
        os.makedirs(d, exist_ok=True)

    df.to_csv(os.path.join(all_dir, 'data.csv'), index=False, date_format=TIMESTAMP_CSV_FORMAT)

    for year, year_df in df.groupby(df['ts'].dt.year):
        year_path = os.path.join(year_dir, f'data_{year}.csv')
        year_df.to_csv(year_path, index=False, date_format=TIMESTAMP_CSV_FORMAT)
        print(f"[Step1] 写 {year_path} ({len(year_df):,} 行)")
        for name, dev_df in year_df.groupby('d_name'):
            dev_df.to_csv(
                os.path.join(device_dir, f'data_{year}_{name}.csv'),
                index=False,
                date_format=TIMESTAMP_CSV_FORMAT,
            )

    # env.csv（level/d_type/d_func/d_name，与 hh105 格式一致；房间信息未知则不写 room 行）
    env_rows = [
        {'level': 2.0, 'd_type': meta[n][0], 'd_func': meta[n][1], 'd_name': n}
        for n in sorted(meta)
    ]
    env_df = pd.DataFrame(env_rows, columns=['level', 'd_type', 'd_func', 'd_name'])
    env_df.to_csv(os.path.join(out_dir, 'env.csv'), index=False)
    print(f"[Step1] 完成，设备总数: {len(meta)}")
    return df


def step2_select_devices(
    df: pd.DataFrame,
    min_events: int,
    device_prefixes: list[str],
) -> pd.DataFrame:
    """按设备名前缀筛连续设备，事件量阈值过滤，降到 3 列。"""
    prefixes = tuple(device_prefixes)
    dev_df = df[df['d_name'].astype(str).str.startswith(prefixes)].copy()
    counts = dev_df['d_name'].value_counts()
    print(f"\n[Step2] 设备前缀 {list(prefixes)} 事件量：")
    for name, c in counts.sort_index().items():
        flag = '' if c > min_events else '  <- 低于阈值，剔除'
        print(f"  {name}: {c:,}{flag}")
    keep = sorted(counts[counts > min_events].index.tolist())
    dropped = sorted(counts[counts <= min_events].index.tolist())
    print(f"[Step2] 阈值 >{min_events}: 保留 {len(keep)} 个, 剔除 {dropped}")

    out = dev_df[dev_df['d_name'].isin(keep)][['ts', 'd_name', 'd_value']]
    out = out.sort_values('ts', kind='mergesort').reset_index(drop=True)
    if out.empty:
        raise ValueError("设备筛选后为空，请检查 --device-prefix 或 --min-events")
    print(f"[Step2] 三列事件流: {len(out):,} 行, 值域 [{out['d_value'].min()}, {out['d_value'].max()}]")
    return out


def step3_4_split_and_write(df: pd.DataFrame, out_dir: str, out_prefix: str):
    """按事件条数 80/10/10 时序切分并写训练 CSV。"""
    n = len(df)
    i1, i2 = int(0.8 * n), int(0.9 * n)
    splits = {'train': df.iloc[:i1], 'val': df.iloc[i1:i2], 'test': df.iloc[i2:]}
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n[Step3/4] 80/10/10 切分 (n={n:,}):")
    for split, part in splits.items():
        path = os.path.join(out_dir, f'{out_prefix}_{split}.csv')
        part.to_csv(path, index=False, date_format=TIMESTAMP_CSV_FORMAT)
        if part.empty:
            span = 'EMPTY'
        else:
            span = f"{part['ts'].iloc[0]} ~ {part['ts'].iloc[-1]}"
        print(f"  {split}: {len(part):,} 行  {span}  -> {path}")


def clean_date_token(value: str | None) -> str:
    return (value or 'all').replace('-', '').replace(':', '').replace(' ', '')


def default_out_prefix(
    house: str,
    df: pd.DataFrame,
    n_devices: int,
    device_label: str,
    start_date: str | None,
    end_date: str | None,
) -> str:
    if start_date or end_date:
        return f"{house}_{clean_date_token(start_date)}_{clean_date_token(end_date)}_{n_devices}{device_label}"
    year = int(df['ts'].dt.year.mode()[0])
    return f"data_{year}_{n_devices}{device_label}"


def main():
    parser = argparse.ArgumentParser(description='hh10x raw -> Two-tower 训练 CSV（复刻 hh105 流程）')
    parser.add_argument('--house', required=True, help='如 hh104')
    parser.add_argument('--raw', required=True, help='raw txt 或旧版 zip 路径')
    parser.add_argument('--raw-format', choices=['auto', 'downloader', 'old_zip'], default='auto',
                        help='raw 格式；zip 默认推断为 old_zip')
    parser.add_argument('--raw-member', default=None, help='zip 内 rawdata 成员路径；默认自动查找')
    parser.add_argument('--start-date', default=None, help='可选，保留 >= 该时间的事件，如 2012-07-20')
    parser.add_argument('--end-date', default=None, help='可选，保留 <= 该时间的事件；日期会包含整天')
    parser.add_argument('--timestamp-rounding', choices=['floor', 'round', 'none'], default='none',
                        help='timestamp 对齐方式，默认 none（保留毫秒/微秒）')
    parser.add_argument('--min-events', type=int, default=5000, help='设备事件量阈值（严格大于）')
    parser.add_argument('--device-prefix', action='append', default=None,
                        help='保留的设备名前缀；可重复。默认只保留 LS；LS+T 用 --device-prefix LS --device-prefix T')
    parser.add_argument('--device-label', default=None,
                        help='输出文件名中的设备类型标签；默认由 device-prefix 推断，如 LS 或 LST')
    parser.add_argument('--out-prefix', default=None,
                        help='训练 CSV 输出前缀；不含 _train.csv/_val.csv/_test.csv')
    parser.add_argument('--preprocessed-root', default='/root/autodl-tmp/preprocessed',
                        help='preprocessed 输出根目录（大文件盘）')
    parser.add_argument('--out-dir', default=os.path.join(TWO_TOWER_ROOT, 'data'),
                        help='训练 CSV 输出目录')
    args = parser.parse_args()

    prep_dir = os.path.join(args.preprocessed_root, args.house)
    df5 = step1_raw_to_preprocessed(
        args.raw,
        prep_dir,
        raw_format=args.raw_format,
        raw_member=args.raw_member,
        start_date=args.start_date,
        end_date=args.end_date,
        timestamp_rounding=args.timestamp_rounding,
    )

    # symlink 到 data/SmartHome/preprocessed/{house}，与 hh105 并列
    link = os.path.join(PROJECT_ROOT, 'data', 'SmartHome', 'preprocessed', args.house)
    if not os.path.lexists(link):
        try:
            os.makedirs(os.path.dirname(link), exist_ok=True)
            os.symlink(prep_dir, link)
            print(f"[link] {link} -> {prep_dir}")
        except OSError as exc:  # 软链只是方便查看，失败不影响产物
            print(f"[link] 跳过 symlink（{exc}）")

    device_prefixes = args.device_prefix or ['LS']
    device_label = args.device_label or ''.join(device_prefixes)
    df3 = step2_select_devices(df5, args.min_events, device_prefixes)
    n_devices = df3['d_name'].nunique()
    out_prefix = args.out_prefix or default_out_prefix(
        args.house, df3, n_devices, device_label, args.start_date, args.end_date
    )
    step3_4_split_and_write(df3, args.out_dir, out_prefix)
    print("\n全部完成。")


if __name__ == '__main__':
    main()
