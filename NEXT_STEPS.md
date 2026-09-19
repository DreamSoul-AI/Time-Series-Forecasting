# 下一步行动计划（基于会议结论）

## 📋 任务概述

**算法目标：** 用"双塔 + Cross-Attention"框架在智能家居多设备事件流上做预测（二值+连续）

**工程目标：** 把10个LS设备数据合并训练，用标准mini-batch SGD，不要一次性把全量数据塞进模型

---

## 🔧 Step 1: 修复 SmartHome.__getitem__，添加 device_id 字段

### 问题
当前 `__getitem__` 只返回：
```python
{'data': tensor, 't_start': int}
```

但 `build_dual_device_batch_indices` 需要 `device_id` 来分桶：
```python
did = dataset_split[idx]['device_id']  # ← 这里会报错，因为没有这个字段
```

### 解决方案

**文件：** `src/dataset/smarthome.py`

**修改位置：** 第 83-89 行的 `__getitem__` 方法

**修改前：**
```python
def __getitem__(self, index):
    subset_index = bisect.bisect_left(self.length, index + 1)
    index_ = index if subset_index == 0 else index - self.length[subset_index - 1]
    subset = self.subset[subset_index]
    input = {'data': self.data[subset]['data'][index_], 't_start': self.data[subset]['t_start'][index_]}
    if self.transform is not None:
        input = self.transform(input)
    return input
```

**修改后：**
```python
def __getitem__(self, index):
    subset_index = bisect.bisect_left(self.length, index + 1)
    index_ = index if subset_index == 0 else index - self.length[subset_index - 1]
    subset = self.subset[subset_index]
    
    # 从subset中提取device信息 (格式: room~year~device, 例如 hh105~2015~LS019)
    room, year, device = subset.split('~')
    
    # 将device名称映射为device_id（数字）
    device_id = self.get_device_id(device)
    
    input = {
        'data': self.data[subset]['data'][index_], 
        't_start': self.data[subset]['t_start'][index_],
        'device_id': device_id,  # ← 新增
        'device_name': device,   # ← 新增（可选，方便调试）
        'subset': subset         # ← 新增（可选，方便调试）
    }
    if self.transform is not None:
        input = self.transform(input)
    return input
```

**同时添加 device_id 映射函数：**
```python
def get_device_id(self, device_name):
    """将设备名称映射为数字ID"""
    # 10个LS设备的映射（按数据量排序）
    device_map = {
        'LS019': 1,  'LS015': 2,  'LS007': 3,  'LS014': 4,  'LS004': 5,
        'LS016': 6,  'LS020': 7,  'LS017': 8,  'LS018': 9,  'LS011': 10,
    }
    return device_map.get(device_name, 99)  # 未知设备返回99
```

**插入位置：** 在 `__getitem__` 方法之前（第 82 行左右）

---

## 🔧 Step 2: 移除 max_samples=5000 限制

### 问题
当前配置限制只采样5000条序列，从104万序列中采样太少，容易全是零值。

### 解决方案

**方案A：直接移除限制（推荐）**

修改 `src/train_model.py` 第 107-111 行：
```python
# 修改前
cfg['max_samples'] = cfg.get('max_samples', None)
if cfg['max_samples'] in (0, -1):
    cfg['max_samples'] = None
limit_desc = cfg['max_samples'] if cfg['max_samples'] is not None else '无限制（使用全部数据）'
print(f"📊 训练集数量限制: {limit_desc}")

# 修改后
cfg['max_samples'] = None  # 强制使用全部数据
print(f"📊 训练集数量限制: 无限制（使用全部数据）")
```

**方案B：增加到合理数量**

如果设备跑不动全量数据，可以增加到 10000-20000：
```python
cfg['max_samples'] = 15000  # 从5000增加到15000
```

---

## 🔧 Step 3: 实现非零序列优先采样（可选但推荐）

### 问题
当前随机采样容易采到全零序列（目标值全是0），模型学不到东西。

### 解决方案

在 `src/dataset/dataset.py` 的 `process_dataset` 函数中添加非零过滤：

```python
def filter_nonzero_sequences(dataset, min_nonzero_ratio=0.1):
    """过滤掉目标值全是0的序列"""
    filtered_indices = []
    for idx in range(len(dataset)):
        data = dataset[idx]['data']
        # 假设data是 [seq_len] 的数组
        nonzero_count = np.count_nonzero(data)
        nonzero_ratio = nonzero_count / len(data)
        if nonzero_ratio >= min_nonzero_ratio:
            filtered_indices.append(idx)
    
    print(f"📊 非零序列过滤: {len(filtered_indices)}/{len(dataset)} ({len(filtered_indices)/len(dataset)*100:.1f}%)")
    return dataset.select(filtered_indices)
```

---

## 🔧 Step 4: 小规模smoke test（2-3个设备）

### 目的
验证代码修改正确，forward和loss能正常工作。

### 操作

修改 `src/train_model.py` 第 104 行：
```python
# 测试版本：只用3个设备
merged_subset = 'hh105-2015-LS019~LS015~LS007'  # 3个设备

# 正式版本：10个设备
# merged_subset = 'hh105-2015-LS019~LS015~LS007~LS014~LS004~LS016~LS020~LS017~LS018~LS011'
```

运行训练：
```bash
cd /dkucc/home/sp656/Smart-Home-Assistant-pushu
python src/train_model.py
```

**验证清单：**
- [ ] 训练集大小显示正确（几千到几万样本）
- [ ] 检测到3个设备
- [ ] 每个设备的样本数量合理
- [ ] Batch构建成功
- [ ] 训练loss正常下降
- [ ] 没有内存溢出错误
- [ ] 目标值不全是0（非零比例 > 0%）

---

## 🔧 Step 5: 扩展到10个设备全量训练

测试通过后，恢复10个设备配置：
```python
merged_subset = 'hh105-2015-LS019~LS015~LS007~LS014~LS004~LS016~LS020~LS017~LS018~LS011'
```

---

## 📝 修改优先级

1. **Step 1（必须）** - 添加 device_id 字段，否则采样器会报错
2. **Step 2（必须）** - 移除 max_samples=5000 限制，否则数据太少
3. **Step 4（推荐）** - 先小规模测试，确保代码正确
4. **Step 3（可选）** - 非零序列过滤，提高训练质量
5. **Step 5（最终）** - 全量训练

---

## 🚀 快速开始

如果您想立即开始，最小修改是：

1. 修改 `src/dataset/smarthome.py` 添加 device_id
2. 修改 `src/train_model.py` 移除 max_samples 限制
3. 运行训练

**预计修改时间：** 10-15分钟
**预计训练时间：** 30-60分钟（取决于设备）

---

## ❓ 需要帮助？

如果您需要我帮您直接修改代码，请告诉我，我可以：
1. 直接修改 `smarthome.py` 添加 device_id
2. 直接修改 `train_model.py` 移除限制
3. 创建测试脚本验证修改

**您希望我现在就开始修改吗？**

