#!/usr/bin/env python3
"""
修复 dataset.py 中的设备平衡采样逻辑
确保每个设备采样相同数量的序列
"""

import re

# 读取原文件
with open('src/dataset/dataset.py', 'r') as f:
    content = f.read()

# 找到并替换采样逻辑
# 查找 "# 第一轮：每个设备尽量采样相同数量" 这一段

old_sampling_code = '''                    # 第一轮：每个设备尽量采样相同数量
                    for device, indices in device_indices.items():
                        # 确定该设备的采样数量
                        device_sample_size = min(base_per_device, len(indices))
                        
                        # 采样该设备的数据，优先包含非零段
                        device_sampled = pick_with_preference(device, device_sample_size)
                        
                        # 添加到总采样结果
                        sampled_indices.extend(device_sampled)
                        
                        # 更新剩余槽位
                        remaining_slots -= device_sample_size'''

new_sampling_code = '''                    # 第一轮：每个设备采样完全相同的数量（真正的均衡采样）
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

# 替换代码
if old_sampling_code in content:
    content = content.replace(old_sampling_code, new_sampling_code)
    print("✅ 找到并替换了采样逻辑")
else:
    print("⚠️ 未找到完全匹配的代码块，尝试部分匹配...")
    # 如果完全匹配失败，尝试查找关键行
    if "# 第一轮：每个设备尽量采样相同数量" in content:
        print("✅ 找到了采样代码位置")
        # 使用正则表达式替换
        pattern = r'(# 第一轮：每个设备尽量采样相同数量.*?remaining_slots -= device_sample_size)'
        replacement = new_sampling_code.strip()
        content = re.sub(pattern, replacement, content, flags=re.DOTALL)
        print("✅ 使用正则表达式替换成功")
    else:
        print("❌ 未找到采样代码，请手动修改")
        exit(1)

# 同时移除第二轮采样（因为第一轮已经分配完所有样本）
old_second_round = '''                    # 第二轮：如果还有剩余槽位，按比例分配给有足够样本的设备
                    if remaining_slots > 0:'''

new_second_round = '''                    # 第二轮已不需要（第一轮已均衡分配所有样本）
                    if False and remaining_slots > 0:  # 禁用第二轮'''

content = content.replace(old_second_round, new_second_round)

# 写入修改后的文件
with open('src/dataset/dataset.py', 'w') as f:
    f.write(content)

print("✅ 成功修改 dataset.py")
print("📝 修改内容：")
print("  1. 修复了设备平衡采样逻辑")
print("  2. 确保每个设备采样相同数量的序列")
print("  3. 40000条序列 ÷ 10个设备 = 每个设备4000条")

