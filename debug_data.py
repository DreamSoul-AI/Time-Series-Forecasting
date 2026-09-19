import sys
import os
import numpy as np
import pandas as pd
sys.path.append('src')

def debug_raw_data():
    print("🔍 调试原始数据...")
    
    try:
        # 1. 检查原始数据集
        print("\n=== 1. 检查数据集创建 ===")
        from dataset import make_dataset
        
        # 先删除已处理的数据，强制重新处理
        import shutil
        processed_path = "data/SmartHome/processed/hh105/2015/LS001"
        if os.path.exists(processed_path):
            print(f"删除已处理的数据: {processed_path}")
            shutil.rmtree(processed_path)
        
        # 修复：使用正确的子集名称，并强制重新处理数据
        dataset = make_dataset('SmartHome', 'hh105-2015-LS001')  # 只测试一个连续设备
        
        print(f"训练集类型: {type(dataset['train'])}")
        print(f"训练集大小: {len(dataset['train'])}")
        
        # 2. 检查数据集配置
        print(f"\n=== 2. 检查数据集配置 ===")
        if hasattr(dataset['train'], 'seq_len'):
            print(f"seq_len: {dataset['train'].seq_len}")
            print(f"hop_len: {dataset['train'].hop_len}")
            print(f"min_len: {dataset['train'].min_len}")
        
        # 3. 检查子集信息
        print(f"\n=== 3. 检查子集信息 ===")
        print(f"子集数量: {len(dataset['train'].subset)}")
        print(f"子集: {dataset['train'].subset}")
        
        # 4. 检查原始数据
        print(f"\n=== 4. 检查原始数据 ===")
        if hasattr(dataset['train'], 'data'):
            print(f"数据字典键: {list(dataset['train'].data.keys())}")
            
            # 检查第一个子集的数据
            first_subset = dataset['train'].subset[0]
            if first_subset in dataset['train'].data:
                subset_data = dataset['train'].data[first_subset]
                print(f"\n子集 {first_subset}:")
                print(f"  数据键: {list(subset_data.keys())}")
                print(f"  序列数量: {len(subset_data['data'])}")
                
                # 检查前几个序列的长度
                print(f"  前5个序列长度:")
                for i in range(min(5, len(subset_data['data']))):
                    seq = subset_data['data'][i]
                    print(f"    序列{i}: 长度={len(seq)}, 类型={type(seq)}")
                    if len(seq) > 0:
                        print(f"      前5个值: {seq[:5]}")
                        print(f"      后5个值: {seq[-5:]}")
                        print(f"      统计: min={np.min(seq):.4f}, max={np.max(seq):.4f}, std={np.std(seq):.4f}")
                        
                        # 检查非零值分布
                        nonzero_count = np.count_nonzero(seq)
                        print(f"      非零值: {nonzero_count}/{len(seq)} ({nonzero_count/len(seq)*100:.1f}%)")
        
        # 5. 检查预处理后的数据
        print(f"\n=== 5. 检查单个样本 ===")
        sample = dataset['train'][0]
        print(f"样本键: {list(sample.keys())}")
        print(f"数据形状: {sample['data'].shape if hasattr(sample['data'], 'shape') else len(sample['data'])}")
        print(f"数据类型: {type(sample['data'])}")
        
        if hasattr(sample['data'], 'shape') and len(sample['data']) > 10:
            print(f"数据内容 (前10个点):")
            data_array = sample['data']
            for i in range(min(10, len(data_array))):
                print(f"  点{i}: {data_array[i]}")
            
            print(f"数据内容 (后10个点):")
            for i in range(max(0, len(data_array)-10), len(data_array)):
                print(f"  点{i}: {data_array[i]}")
        
        # 7. 检查更多连续设备的CSV文件
        print(f"\n=== 7. 检查更多连续设备CSV文件 ===")
        continuous_devices = ['LS001', 'LS002', 'LS003', 'T101', 'T102', 'BATP001', 'BATP002', 'BATP003']
        for device in continuous_devices:
            csv_path = f"data/SmartHome/preprocessed/hh105/year/device/data_2015_{device}.csv"
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                print(f"{device}: {len(df)}行, 非零值: {(df['d_value'] != 0).sum()}, 范围: {df['d_value'].min():.1f}-{df['d_value'].max():.1f}")
        
    except Exception as e:
        print(f"处理数据集时出错: {e}")
        import traceback
        traceback.print_exc()
    
    # 6. 检查原始CSV文件
    print(f"\n=== 6. 检查原始CSV文件 ===")
    try:
        # 尝试直接读取一个CSV文件
        csv_path = "data/SmartHome/preprocessed/hh105/year/device/data_2015_LS001.csv"
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            print(f"CSV文件 {csv_path}:")
            print(f"  行数: {len(df)}")
            print(f"  列名: {list(df.columns)}")
            print(f"  前5行:")
            print(df.head())
            print(f"  数值列统计:")
            if 'd_value' in df.columns:
                print(f"    非零值数量: {(df['d_value'] != 0).sum()}")
                print(f"    数值范围: {df['d_value'].min():.4f} - {df['d_value'].max():.4f}")
                print(f"    标准差: {df['d_value'].std():.4f}")
        else:
            print(f"CSV文件不存在: {csv_path}")
            
            # 列出可用的文件
            base_dir = "data/SmartHome/preprocessed"
            if os.path.exists(base_dir):
                print(f"可用的预处理文件:")
                for root, dirs, files in os.walk(base_dir):
                    for file in files[:5]:  # 只显示前5个
                        if file.endswith('.csv'):
                            print(f"  {os.path.join(root, file)}")
            else:
                print(f"预处理目录不存在: {base_dir}")
                
    except Exception as e:
        print(f"读取CSV文件时出错: {e}")

if __name__ == "__main__":
    debug_raw_data() 