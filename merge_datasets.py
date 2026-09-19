import os
import pandas as pd
import shutil
import argparse
from tqdm import tqdm

def merge_device_datasets(devices, year="2015", room="hh105", output_device="merged"):
    """
    合并多个设备的数据集
    
    参数:
    devices: 设备名称列表，例如 ['LS001', 'LS002']
    year: 数据年份，默认为 '2015'
    room: 房间名称，默认为 'hh105'
    output_device: 合并后的设备名称，默认为 'merged'
    
    返回:
    合并后的数据集路径
    """
    print(f"=== 合并设备数据集 ===")
    print(f"设备列表: {', '.join(devices)}")
    print(f"年份: {year}")
    print(f"房间: {room}")
    
    # 检查输入设备是否存在
    base_dir = f"data/SmartHome/preprocessed/{room}/year/device"
    all_files_exist = True
    
    # 确保目录存在
    os.makedirs(base_dir, exist_ok=True)
    
    for device in devices:
        file_path = os.path.join(base_dir, f"data_{year}_{device}.csv")
        if not os.path.exists(file_path):
            print(f"错误: 找不到设备数据文件 {file_path}")
            all_files_exist = False
    
    if not all_files_exist:
        print("合并失败: 部分设备数据文件不存在")
        return None
    
    # 读取并合并数据
    print("\n正在读取并合并数据...")
    merged_df = None
    
    for device in tqdm(devices):
        file_path = os.path.join(base_dir, f"data_{year}_{device}.csv")
        df = pd.read_csv(file_path)
        
        if merged_df is None:
            merged_df = df
        else:
            merged_df = pd.concat([merged_df, df], ignore_index=True)
    
    # 按时间戳排序
    if 'ts' in merged_df.columns:
        print("按时间戳排序数据...")
        merged_df['ts'] = pd.to_datetime(merged_df['ts'])
        merged_df.sort_values('ts', inplace=True)
        merged_df.reset_index(drop=True, inplace=True)
    
    # 保存合并后的数据集
    output_file = os.path.join(base_dir, f"data_{year}_{output_device}.csv")
    merged_df.to_csv(output_file, index=False)
    print(f"\n✅ 合并完成! 数据已保存到: {output_file}")
    print(f"总行数: {len(merged_df)}")
    
    # 创建处理后的数据目录
    processed_dir = f"data/SmartHome/processed/{room}/{year}/{output_device}"
    os.makedirs(processed_dir, exist_ok=True)
    print(f"已创建处理目录: {processed_dir}")
    
    return output_file

def update_config(devices, output_device="merged"):
    """
    更新配置文件，使其使用合并后的数据集
    """
    config_file = "src/config.yml"
    if not os.path.exists(config_file):
        print(f"警告: 找不到配置文件 {config_file}")
        return
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config_content = f.read()
    
    # 更新数据集名称
    new_content = config_content.replace(
        "data_name: SmartHome-hh105-2015-all", 
        f"data_name: SmartHome-hh105-2015-{output_device}"
    )
    
    # 更新缓存目录
    new_content = new_content.replace(
        "cache_dir: data/cache/hh105_balanced",
        f"cache_dir: data/cache/hh105_{output_device}"
    )
    
    # 写回配置文件
    with open(config_file, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print(f"\n✅ 已更新配置文件 {config_file}")
    print(f"数据集名称已更改为: SmartHome-hh105-2015-{output_device}")

def main():
    # 默认设置，不需要命令行参数
    devices = ["LS001", "LS002"]
    year = "2015"
    room = "hh105"
    output_device = "LS001_LS002"
    update_config_flag = True
    
    # 如果提供了命令行参数，则使用命令行参数
    if len(os.sys.argv) > 1:
        parser = argparse.ArgumentParser(description='合并多个设备的数据集')
        parser.add_argument('--devices', type=str, default="LS001,LS002", 
                            help='要合并的设备列表，用逗号分隔，例如 "LS001,LS002"')
        parser.add_argument('--year', type=str, default='2015',
                            help='数据年份，默认为 2015')
        parser.add_argument('--room', type=str, default='hh105',
                            help='房间名称，默认为 hh105')
        parser.add_argument('--output', type=str, default='LS001_LS002',
                            help='合并后的设备名称，默认为 LS001_LS002')
        parser.add_argument('--update-config', action='store_true', default=True,
                            help='是否更新配置文件以使用合并后的数据集')
        
        args = parser.parse_args()
        devices = args.devices.split(',')
        year = args.year
        room = args.room
        output_device = args.output
        update_config_flag = args.update_config
    
    # 检查数据集目录结构
    setup_dataset_structure(year, room)
    
    # 合并数据集
    output_file = merge_device_datasets(devices, year, room, output_device)
    
    if output_file and update_config_flag:
        update_config(devices, output_device)
    
    print("\n=== 后续步骤 ===")
    print("1. 运行 src/make_dataset.py 来处理合并后的数据集")
    print("2. 运行 src/train_model.py 来训练模型")

def setup_dataset_structure(year="2015", room="hh105"):
    """
    确保数据集目录结构存在
    """
    directories = [
        'data',
        f'data/SmartHome',
        f'data/SmartHome/raw',
        f'data/SmartHome/preprocessed',
        f'data/SmartHome/preprocessed/{room}',
        f'data/SmartHome/preprocessed/{room}/all',
        f'data/SmartHome/preprocessed/{room}/year',
        f'data/SmartHome/preprocessed/{room}/year/device',
        f'data/SmartHome/processed',
        f'data/SmartHome/processed/{room}',
        f'data/SmartHome/processed/{room}/{year}'
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✓ 创建目录: {directory}")

if __name__ == "__main__":
    main() 