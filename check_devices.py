import pandas as pd
import os

print("=== 检查所有设备类型 ===\n")

if os.path.exists('data_2015.csv'):
    df = pd.read_csv('data_2015.csv')
    devices = sorted(df['d_name'].unique())
    
    print(f"总设备数量: {len(devices)}")
    print("\n所有设备:")
    
    # 按设备前缀分类
    device_types = {}
    for device in devices:
        prefix = device[:2] if len(device) >= 2 else device
        if prefix not in device_types:
            device_types[prefix] = []
        device_types[prefix].append(device)
    
    for prefix, device_list in sorted(device_types.items()):
        print(f"\n{prefix}类设备 ({len(device_list)}个):")
        for device in device_list:
            # 检查设备数据的特征
            device_data = df[df['d_name'] == device]['d_value']
            unique_values = device_data.unique()
            value_range = f"{device_data.min():.2f}-{device_data.max():.2f}"
            
            # 判断是否为连续值
            if len(unique_values) <= 5:
                print(f"  {device}: 可能是二值/离散设备 (唯一值: {len(unique_values)}, 值: {sorted(unique_values)[:5]})")
            else:
                print(f"  {device}: 可能是连续设备 (唯一值: {len(unique_values)}, 范围: {value_range})")
else:
    print("未找到 data_2015.csv 文件") 