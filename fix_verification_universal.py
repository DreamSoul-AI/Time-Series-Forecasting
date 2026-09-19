#!/usr/bin/env python3
"""
通用修复：改进设备验证逻辑
使用索引映射而不是时间戳匹配
"""

import re

print("=" * 60)
print("修复设备平衡采样的验证逻辑")
print("=" * 60)

# 读取文件
with open('src/dataset/dataset.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# 查找验证代码的位置
verification_start = -1
for i, line in enumerate(lines):
    if '验证采样结果' in line or 'device_counts = {}' in line:
        verification_start = i
        break

if verification_start == -1:
    print("❌ 未找到验证代码")
    exit(1)

print(f"✅ 找到验证代码位置: 第 {verification_start + 1} 行")

# 查找验证代码块的范围
verification_end = verification_start
indent_level = len(lines[verification_start]) - len(lines[verification_start].lstrip())

for i in range(verification_start + 1, min(verification_start + 50, len(lines))):
    line = lines[i]
    if line.strip() == '':
        continue
    current_indent = len(line) - len(line.lstrip())
    if current_indent <= indent_level and line.strip() and not line.strip().startswith('#'):
        verification_end = i
        break
else:
    verification_end = min(verification_start + 30, len(lines))

print(f"验证代码块范围: 第 {verification_start + 1} 到 {verification_end} 行")

# 显示原始代码
print("\n原始验证代码:")
print("".join(lines[verification_start:verification_end]))

# 生成新的验证代码
new_verification = '''                    # 验证采样结果（使用索引映射，避免时间戳匹配错误）
                    # 首先建立原始索引到设备的映射
                    index_to_device = {}
                    current_idx = 0
                    for subset in dataset[split].subset:
                        if subset in dataset[split].data:
                            parts = subset.split('~')
                            device_name = parts[2] if len(parts) >= 3 else "unknown"
                            subset_data = dataset[split].data[subset]
                            seq_count = len(subset_data['data'])
                            for i in range(seq_count):
                                index_to_device[current_idx + i] = device_name
                            current_idx += seq_count
                    
                    # 统计每个设备的采样数量
                    device_counts = {}
                    for orig_idx in sampled_indices:
                        found_device = index_to_device.get(int(orig_idx), "unknown")
                        if found_device not in device_counts:
                            device_counts[found_device] = 0
                        device_counts[found_device] += 1
'''

# 替换验证代码
lines[verification_start:verification_end] = [new_verification]

# 写入文件
with open('src/dataset/dataset.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print("\n" + "=" * 60)
print("✅ 修复完成！")
print("=" * 60)
print("\n📝 修改内容：")
print("  1. 建立原始索引到设备的映射表（index_to_device）")
print("  2. 验证时通过索引直接查找设备，而不是通过时间戳匹配")
print("  3. 避免了时间戳重复导致的设备识别错误")
print("\n🎯 修复原理：")
print("  - 原方法：通过 t_start 时间戳匹配 → 不可靠（时间戳可能重复）")
print("  - 新方法：通过原始索引映射 → 可靠（索引唯一对应设备）")
print("\n🔄 请重新运行训练脚本，验证结果应该显示：")
print("  每个设备约 4000 个序列（40000 ÷ 10 = 4000）")

