import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import os

def analyze_zero_distribution():
    """分析LS001数据集中零值的分布情况"""
    print("分析LS001数据集中零值的分布情况...")
    
    # 读取原始数据
    file_path = "data/SmartHome/preprocessed/hh105/year/device/data_2015_LS001.csv"
    if not os.path.exists(file_path):
        print(f"错误: 文件不存在: {file_path}")
        return
    
    # 读取CSV文件
    df = pd.read_csv(file_path)
    print(f"数据集总行数: {len(df)}")
    
    # 转换时间戳
    df['ts'] = pd.to_datetime(df['ts'])
    
    # 统计零值
    zero_values = df[df['d_value'] == 0.0]
    print(f"零值数量: {len(zero_values)} ({len(zero_values)/len(df)*100:.2f}%)")
    
    # 检查零值的时间分布
    if len(zero_values) > 0:
        print("\n零值的时间分布:")
        zero_values['hour'] = zero_values['ts'].dt.hour
        hour_counts = zero_values.groupby('hour').size()
        print(hour_counts)
        
        # 检查连续零值
        df['is_zero'] = (df['d_value'] == 0.0)
        df['zero_group'] = (df['is_zero'] != df['is_zero'].shift()).cumsum()
        zero_runs = df[df['is_zero']].groupby('zero_group').size().reset_index(name='length')
        
        if len(zero_runs) > 0:
            print(f"\n连续零值段数量: {len(zero_runs)}")
            print(f"最长连续零值段长度: {zero_runs['length'].max()}")
            print(f"连续零值段长度分布:")
            print(zero_runs['length'].value_counts().sort_index())
            
            # 检查长度超过96的连续零段
            long_zero_runs = zero_runs[zero_runs['length'] >= 96]
            print(f"\n长度>=96的连续零段数量: {len(long_zero_runs)}")
            
            if len(long_zero_runs) > 0:
                print("这些长连续零段可能会导致目标区间全为0的情况")
    
    # 模拟滑动窗口采样，检查目标区间
    print("\n模拟滑动窗口采样，检查目标区间...")
    
    # 进行插值处理，确保数据点间隔均匀
    # 这里假设原始数据可能不是等间隔的，需要插值
    df_sorted = df.sort_values(by='ts')
    ts_values = df_sorted['ts'].values.astype(np.int64) // 10**9  # 转换为秒
    d_values = df_sorted['d_value'].values
    
    # 创建等间隔时间序列
    start_time = ts_values.min()
    end_time = ts_values.max()
    step = 300  # 5分钟间隔
    uniform_ts = np.arange(start_time, end_time, step)
    
    # 插值
    from scipy.interpolate import interp1d
    f = interp1d(ts_values, d_values, kind='previous', bounds_error=False, fill_value=0)
    uniform_values = f(uniform_ts)
    
    # 模拟滑动窗口
    seq_len = 1200  # 序列长度
    hop_len = 300   # 跳跃长度
    target_start = 384  # 目标区间起点
    target_end = 480    # 目标区间终点
    
    # 生成窗口起点
    window_starts = np.arange(0, len(uniform_values) - seq_len, hop_len)
    print(f"可能的窗口数量: {len(window_starts)}")
    
    # 统计目标区间全为0的窗口数量
    zero_targets = 0
    nonzero_targets = 0
    target_zero_ratios = []
    
    for start in window_starts:
        window = uniform_values[start:start+seq_len]
        target = window[target_start:target_end]
        
        if len(target) == target_end - target_start:  # 确保目标区间长度正确
            zero_ratio = np.sum(target == 0) / len(target)
            target_zero_ratios.append(zero_ratio)
            
            if np.all(target == 0):
                zero_targets += 1
            else:
                nonzero_targets += 1
    
    print(f"目标区间全为0的窗口数量: {zero_targets} ({zero_targets/(zero_targets+nonzero_targets)*100:.2f}%)")
    print(f"目标区间非全0的窗口数量: {nonzero_targets} ({nonzero_targets/(zero_targets+nonzero_targets)*100:.2f}%)")
    
    # 统计目标区间零值比例分布
    zero_ratio_bins = np.linspace(0, 1, 11)  # 0%, 10%, 20%, ..., 100%
    zero_ratio_hist, _ = np.histogram(target_zero_ratios, bins=zero_ratio_bins)
    
    print("\n目标区间零值比例分布:")
    for i in range(len(zero_ratio_bins)-1):
        print(f"{zero_ratio_bins[i]*100:.0f}%-{zero_ratio_bins[i+1]*100:.0f}%: {zero_ratio_hist[i]} 个窗口")
    
    # 输出一些示例窗口的目标区间值
    print("\n示例窗口的目标区间值:")
    sample_indices = np.random.choice(len(window_starts), min(5, len(window_starts)), replace=False)
    for i, idx in enumerate(sample_indices):
        start = window_starts[idx]
        window = uniform_values[start:start+seq_len]
        target = window[target_start:target_end]
        
        print(f"窗口 {i+1}:")
        print(f"  目标区间起点索引: {start+target_start}")
        print(f"  目标区间终点索引: {start+target_end}")
        print(f"  目标区间零值比例: {np.sum(target == 0)/len(target)*100:.2f}%")
        print(f"  目标区间前10个值: {target[:10]}")
        print(f"  目标区间后10个值: {target[-10:]}")

if __name__ == "__main__":
    analyze_zero_distribution() 