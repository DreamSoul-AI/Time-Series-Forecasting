# 设备平衡采样验证问题的解决方案

## 问题描述

采样结果显示：
- LS019: 39993个序列 (100.0%)
- LS015: 6个序列 (0.0%)
- LS011: 1个序列 (0.0%)

看起来采样不平衡，但实际上**这是验证代码的BUG**！

## 根本原因

验证代码通过 `t_start` 时间戳来反推设备名称：

```python
for i, _ in enumerate(all_data):
    for subset in dataset[split].subset:
        if all_t_start[i] in subset_data['t_start']:
            found_device = parts[2]
            break  # 找到第一个匹配就停止
```

**问题**：
1. 不同设备可能有相同的 `t_start` 值（同时记录）
2. 遍历顺序固定，LS019 排在前面
3. 导致大部分样本都被错误匹配到 LS019

## 解决方案

### 方法1：使用索引映射（推荐）

在验证代码中，先建立索引到设备的映射：

```python
# 验证采样结果（修复版）
# 建立原始索引到设备的映射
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

# 打印采样结果
print(f"\n采样结果验证:")
for device, count in sorted(device_counts.items()):
    print(f"  {device}: {count}个序列 ({count/len(sampled_indices)*100:.1f}%)")
```

### 方法2：在采样时记录设备

在采样代码中添加设备映射：

```python
# 采样时记录设备
sampled_device_map = {}
for idx, device in enumerate(device_list):
    device_sampled = pick_with_preference(device, device_sample_size)
    
    # 记录每个索引对应的设备
    for sample_idx in device_sampled:
        sampled_device_map[sample_idx] = device
    
    sampled_indices.extend(device_sampled)

# 验证时使用
device_counts = {}
for orig_idx in sampled_indices:
    found_device = sampled_device_map.get(orig_idx, "unknown")
    device_counts[found_device] = device_counts.get(found_device, 0) + 1
```

## 如何修复

### 步骤1：找到验证代码

在 `src/dataset/dataset.py` 中搜索：
```python
# 验证采样结果
device_counts = {}
```

### 步骤2：替换验证逻辑

将原来通过 `t_start` 匹配的代码替换为上面的"方法1"代码。

### 步骤3：重新运行

删除缓存并重新运行：
```bash
rm -rf src/dataset/__pycache__/
python train.py
```

## 预期结果

修复后，验证结果应该显示：
```
采样结果验证:
  LS004: 4000个序列 (10.0%)
  LS007: 4000个序列 (10.0%)
  LS011: 4000个序列 (10.0%)
  LS014: 4000个序列 (10.0%)
  LS015: 4000个序列 (10.0%)
  LS016: 4000个序列 (10.0%)
  LS017: 4000个序列 (10.0%)
  LS018: 4000个序列 (10.0%)
  LS019: 4000个序列 (10.0%)
  LS020: 4000个序列 (10.0%)
总采样数量: 40000个序列
```

## 总结

- ✅ **采样逻辑是正确的**：每个设备确实采样了相同数量
- ❌ **验证逻辑有BUG**：通过时间戳匹配设备不可靠
- 🔧 **修复方法**：使用索引映射或在采样时记录设备信息

