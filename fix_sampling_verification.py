#!/usr/bin/env python3
"""
修复设备平衡采样的验证逻辑
在采样时记录设备信息，而不是事后通过t_start反推
"""

import re

# 读取文件
with open('src/dataset/dataset.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 查找采样代码部分，在采样时记录设备映射
old_code_1 = '''                    # 第一轮：每个设备采样完全相同的数量（真正的均衡采样）
                    samples_per_device = pre_sample_size // num_devices
                    remainder = pre_sample_size % num_devices
                    
                    device_list = sorted(device_indices.keys())  # 排序确保可重复性
                    
                    for idx, device in enumerate(device_list):
                        indices = device_indices[device]
                        
                        # 前几个设备多采样1个（处理余数）
                        device_sample_size = samples_per_device + (1 if idx < remainder else 0)
                        
                        # 如果设备样本不足，重复采样
                        if len(indices) < device_sample_size:
                            print(f"⚠️ {device} 样本不足({len(indices)}个)，将重复采样到{device_sample_size}个")
                            device_sampled = pick_with_preference(device, device_sample_size)
                        else:
                            # 采样该设备的数据，优先包含非零段
                            device_sampled = pick_with_preference(device, device_sample_size)
                        
                        # 添加到总采样结果
                        sampled_indices.extend(device_sampled)
                        
                        # 更新剩余槽位
                        remaining_slots -= len(device_sampled)'''

new_code_1 = '''                    # 第一轮：每个设备采样完全相同的数量（真正的均衡采样）
                    samples_per_device = pre_sample_size // num_devices
                    remainder = pre_sample_size % num_devices
                    
                    device_list = sorted(device_indices.keys())  # 排序确保可重复性
                    
                    # 记录每个采样索引对应的设备（用于正确验证）
                    sampled_device_map = {}
                    
                    for idx, device in enumerate(device_list):
                        indices = device_indices[device]
                        
                        # 前几个设备多采样1个（处理余数）
                        device_sample_size = samples_per_device + (1 if idx < remainder else 0)
                        
                        # 如果设备样本不足，重复采样
                        if len(indices) < device_sample_size:
                            print(f"⚠️ {device} 样本不足({len(indices)}个)，将重复采样到{device_sample_size}个")
                            device_sampled = pick_with_preference(device, device_sample_size)
                        else:
                            # 采样该设备的数据，优先包含非零段
                            device_sampled = pick_with_preference(device, device_sample_size)
                        
                        # 记录每个采样索引对应的设备
                        for sample_idx in device_sampled:
                            sampled_device_map[sample_idx] = device
                        
                        # 添加到总采样结果
                        sampled_indices.extend(device_sampled)
                        
                        # 更新剩余槽位
                        remaining_slots -= len(device_sampled)'''

# 替换采样代码
if old_code_1 in content:
    content = content.replace(old_code_1, new_code_1)
    print("✅ 步骤1: 添加设备映射记录")
else:
    print("⚠️ 未找到采样代码，可能已经修改过")

# 修复验证代码
old_code_2 = '''                    # 验证采样结果
                    device_counts = {}
                    current_idx = 0
                    for i, _ in enumerate(all_data):
                        # 找出该样本对应的设备
                        found_device = "unknown"
                        for subset in dataset[split].subset:
                            if subset in dataset[split].data:
                                subset_data = dataset[split].data[subset]
                                if i < len(all_t_start) and all_t_start[i] in subset_data['t_start']:
                                    parts = subset.split('~')
                                    if len(parts) >= 3:
                                        found_device = parts[2]
                                    break
                        
                        # 统计设备数量
                        if found_device not in device_counts:
                            device_counts[found_device] = 0
                        device_counts[found_device] += 1'''

new_code_2 = '''                    # 验证采样结果（使用采样时记录的设备映射）
                    device_counts = {}
                    for i, orig_idx in enumerate(sampled_indices):
                        # 从映射中获取设备名称
                        found_device = sampled_device_map.get(orig_idx, "unknown")
                        
                        # 统计设备数量
                        if found_device not in device_counts:
                            device_counts[found_device] = 0
                        device_counts[found_device] += 1'''

# 替换验证代码
if old_code_2 in content:
    content = content.replace(old_code_2, new_code_2)
    print("✅ 步骤2: 修复验证逻辑")
else:
    print("⚠️ 未找到验证代码，可能已经修改过")

# 写入文件
with open('src/dataset/dataset.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("\n✅ 修复完成！")
print("\n📝 修改说明：")
print("  1. 在采样时记录每个样本对应的设备（sampled_device_map）")
print("  2. 验证时直接使用记录的设备信息，而不是通过t_start反推")
print("  3. 这样可以确保验证结果准确反映实际的采样分布")
print("\n🔄 请重新运行训练脚本查看正确的采样结果")

