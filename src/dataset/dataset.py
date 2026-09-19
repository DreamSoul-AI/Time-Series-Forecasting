import dataset
import numpy as np
import os
import torch
from collections import defaultdict, Counter
from datasets import Dataset, load_from_disk
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.data.dataloader import default_collate
from config import cfg
import pandas as pd
import multiprocessing

data_stats = {'MNIST': ((0.1307,), (0.3081,)), 'FashionMNIST': ((0.2860,), (0.3530,)),
              'CIFAR10': ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
              'CIFAR100': ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
              'SVHN': ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970))}


def make_dataset(data_name, subset_name, verbose=True):
    dataset_ = {}
    if verbose:
        print('fetching data {}...'.format(data_name))
    root = os.path.join('data', data_name)  # 数据路径root: data\SmartHome
    if data_name in ['MNIST', 'FashionMNIST']:
        dataset_['train'] = eval('dataset.{}(root=root, split="train", '
                                 'transform=dataset.Compose([transforms.ToTensor()]))'.format(data_name))
        dataset_['test'] = eval('dataset.{}(root=root, split="test", '
                                'transform=dataset.Compose([transforms.ToTensor()]))'.format(data_name))
        dataset_['train'].transform = dataset.Compose([
            transforms.ToTensor(),
            transforms.Normalize(*data_stats[data_name])])
        dataset_['test'].transform = dataset.Compose([
            transforms.ToTensor(),
            transforms.Normalize(*data_stats[data_name])])
    elif data_name in ['CIFAR10', 'CIFAR100']:
        dataset_['train'] = eval('dataset.{}(root=root, split="train", '
                                 'transform=dataset.Compose([transforms.ToTensor()]))'.format(data_name))
        dataset_['test'] = eval('dataset.{}(root=root, split="test", '
                                'transform=dataset.Compose([transforms.ToTensor()]))'.format(data_name))
        dataset_['train'].transform = dataset.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
            transforms.ToTensor(),
            transforms.Normalize(*data_stats[data_name])])
        dataset_['test'].transform = dataset.Compose([
            transforms.ToTensor(),
            transforms.Normalize(*data_stats[data_name])])
    elif data_name in ['SVHN']:
        dataset_['train'] = eval('dataset.{}(root=root, split="train", '
                                 'transform=dataset.Compose([transforms.ToTensor()]))'.format(data_name))
        dataset_['test'] = eval('dataset.{}(root=root, split="test", '
                                'transform=dataset.Compose([transforms.ToTensor()]))'.format(data_name))
        dataset_['train'].transform = dataset.Compose([
            transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
            transforms.ToTensor(),
            transforms.Normalize(*data_stats[data_name])])
        dataset_['test'].transform = dataset.Compose([
            transforms.ToTensor(),
            transforms.Normalize(*data_stats[data_name])])
    elif data_name in ['SmartHome']:
        # dataset.Preprocess('data', data_name)  # 注释掉，因为我们已经有预处理好的数据
        reprocess_smarthome = bool(cfg.get('reprocess_smarthome', False))
        if verbose and reprocess_smarthome:
            print('SmartHome: reprocess_smarthome=True (将重建 data/SmartHome/processed 下的序列)')
        dataset_['train'] = dataset.SmartHome(root=root, split='train', subset=subset_name, reprocess=reprocess_smarthome)
        dataset_['test'] = dataset.SmartHome(root=root, split='test', subset=subset_name, reprocess=reprocess_smarthome)
    else:
        raise ValueError('Not valid dataset name')
    if verbose:
        print('data ready')
    return dataset_


def input_collate(input):
    first = input[0]
    batch = {}
    for k, v in first.items():
        if v is not None and not isinstance(v, str):
            if isinstance(v, torch.Tensor):
                batch[k] = torch.stack([f[k] for f in input])
            elif isinstance(v, np.ndarray):
                batch[k] = torch.tensor(np.stack([f[k] for f in input]))
            else:
                batch[k] = torch.tensor([f[k] for f in input])
    return batch


def make_data_collate(collate_mode):
    if collate_mode == 'dict':
        return input_collate
    elif collate_mode == 'default':
        return default_collate
    else:
        raise ValueError('Not valid collate mode')


def make_data_loader(dataset, batch_size, num_steps=None, step=0, step_period=1, pin_memory=True,
                     num_workers=0, collate_mode='dict', seed=0, shuffle=True):
    data_loader = {}
    for k in dataset:
        if k == 'train' and num_steps is not None:
            num_samples = batch_size[k] * (num_steps - step) * step_period
            if num_samples > 0:
                generator = torch.Generator()
                generator.manual_seed(seed)
                sampler = torch.utils.data.RandomSampler(dataset[k], replacement=False, num_samples=num_samples,
                                                         generator=generator)
                data_loader[k] = DataLoader(dataset=dataset[k], batch_size=batch_size[k], sampler=sampler,
                                            pin_memory=pin_memory, num_workers=num_workers,
                                            collate_fn=make_data_collate(collate_mode),
                                            worker_init_fn=np.random.seed(seed))
        else:
            if k == 'train':
                data_loader[k] = DataLoader(dataset=dataset[k], batch_size=batch_size[k], shuffle=shuffle,
                                            pin_memory=pin_memory, num_workers=num_workers,
                                            collate_fn=make_data_collate(collate_mode),
                                            worker_init_fn=np.random.seed(seed))
            else:
                data_loader[k] = DataLoader(dataset=dataset[k], batch_size=batch_size[k], shuffle=False,
                                            pin_memory=pin_memory, num_workers=num_workers,
                                            collate_fn=make_data_collate(collate_mode),
                                            worker_init_fn=np.random.seed(seed))
    return data_loader


def process_dataset(dataset, tokenizer):
    max_length = cfg.get('max_length', 'longest')
    window_length = dataset['train'].seq_len

    # -----------------------------
    # 缓存与参数设置
    # -----------------------------
    cache_dir = cfg.get('cache_dir', os.path.join('data', cfg['data_name'], 'cache', cfg.get('subset_name', 'all')))
    use_cache = False  # 强制禁用缓存加载，重新处理数据
    save_cache = cfg.get('save_cache', True)

    # 如果缓存存在并启用，直接加载
    if use_cache and os.path.exists(cache_dir):
        print(f"Loading processed dataset from cache: {cache_dir}")
        processed_dataset = {}
        for split in ['train', 'test']:
            split_path = os.path.join(cache_dir, split)
            if os.path.exists(split_path):
                processed_dataset[split] = load_from_disk(split_path)
            else:
                raise FileNotFoundError(f"Cache miss: {split_path}")

        cfg['data_size'] = {k: len(processed_dataset[k]) for k in processed_dataset}
        if 'num_epochs' in cfg:
            cfg['num_steps'] = int(np.ceil(len(processed_dataset['train']) / cfg['batch_size'])) * cfg['num_epochs']
            cfg['eval_period'] = int(np.ceil(len(processed_dataset['train']) / cfg['batch_size']))
            cfg[cfg['tag']]['optimizer']['num_steps'] = cfg['num_steps']
        return processed_dataset

    # tokenizer 预处理参数
    map_batch_size = cfg.get('map_batch_size', 16)
    map_num_proc = cfg.get('map_num_proc', min(4, multiprocessing.cpu_count()))
    sample_limit = cfg.get('max_samples', None)

    def preprocess_function(examples):
        data = tokenizer(examples, window_length=window_length, max_length=max_length, padding=True, truncation=True,
                         return_tensors='pt')
        model_inputs = {'data': data['data'], 'attention_mask': data['attention_mask'],
                        'control_mask': data['control_mask']}
        return model_inputs

    processed_dataset = {}
    # 分别对训练集和测试集进行处理
    for split in dataset:
        # SmartHome数据集的特殊处理
        if hasattr(dataset[split], 'data_name') and dataset[split].data_name == 'SmartHome':
            # 从数据集中收集所有数据
            all_data = []
            all_t_start = []
            all_device_name = []
            
            for subset in dataset[split].subset:
                if subset in dataset[split].data:
                    subset_data = dataset[split].data[subset]
                    parts = subset.split('~')
                    device_name = parts[2] if len(parts) >= 3 else 'unknown'
                    all_data.extend(subset_data['data'])
                    all_t_start.extend(subset_data['t_start'])
                    all_device_name.extend([device_name] * len(subset_data['data']))

            # 检测“历史错误预处理”导致的异常长度（常见现象：seq_len=1200 但实际只有 4）
            if all_data:
                probe_n = min(200, len(all_data))
                probe_indices = np.random.choice(len(all_data), size=probe_n, replace=False)
                probe_lengths = [len(all_data[int(i)]) for i in probe_indices]
                median_len = float(np.median(probe_lengths)) if probe_lengths else 0.0
                expected_len = float(getattr(dataset[split], 'seq_len', 0) or 0)
                tm_cfg = cfg.get('timemixer', {}) if isinstance(cfg.get('timemixer', {}), dict) else {}
                default_required = int(tm_cfg.get('seq_len', 384) + tm_cfg.get('pred_len', 96))
                required_len = int(cfg.get('required_raw_seq_len', default_required))
                fail_on_short = bool(cfg.get('fail_on_short_sequences', True))
                looks_like_legacy_bug = (expected_len >= 100 and median_len <= max(10.0, expected_len * 0.1))
                too_short_for_training = (median_len > 0 and median_len < required_len)

                if looks_like_legacy_bug or too_short_for_training:
                    msg = (
                        "\n❌ SmartHome 序列长度异常："
                        f"期望约 {int(expected_len)}，抽样中位数为 {int(median_len)}。\n"
                        f"当前训练至少需要 {required_len} 个点（例如 384 输入 + 96 预测）。\n"
                        "这通常是旧版预处理写错导致（比如把 1200/300=4 当成序列长度）。\n"
                        "处理方式：设置 cfg['reprocess_smarthome']=True 重新生成 data/SmartHome/processed，"
                        "或删除 data/SmartHome/processed 后重跑。"
                    )
                    if fail_on_short:
                        raise ValueError(msg)
                    else:
                        print(msg)
            
            # 限制样本数量，便于快速调试
            if sample_limit is not None:
                print(f"\n=== 采样过程说明 ===")
                print(f"原始总序列数: {len(all_data)}")
                print(f"目标采样数: {sample_limit}")
                
                # 解释序列来源
                print(f"序列生成方式:")
                print(f"  - 每个设备的时间序列按 seq_len=1200, hop_len=300 切分")
                print(f"  - 即每1200个时间点为一个序列，每300个点滑动一次")
                print(f"  - 所有设备的所有序列合并到一起")
            
            # 统计原始数据的分布情况
            print(f"\n=== 数据统计分析 ===")
            print(f"总序列数: {len(all_data)}")
            
            # 从子集名称分析设备类型（因为数据来源于不同设备的子集）
            subset_device_map = {}
            for subset in dataset[split].subset:
                if subset in dataset[split].data:
                    # subset格式: "hh105~2015~LS005"
                    parts = subset.split('~')
                    if len(parts) >= 3:
                        device_name = parts[2]  # 设备名
                        subset_data = dataset[split].data[subset]
                        seq_count = len(subset_data['data'])
                        subset_device_map[device_name] = subset_device_map.get(device_name, 0) + seq_count
            
            # 设备分类
            binary_devices = []
            continuous_devices = []
            
            for device_name, count in sorted(subset_device_map.items()):
                # 判断设备类型
                is_binary = False
                device_category = "未知"
                
                if device_name.startswith('Button'):
                    is_binary = True
                    device_category = "按钮"
                elif device_name.startswith('D00'):
                    is_binary = True
                    device_category = "门传感器"
                elif device_name.startswith('M0') or device_name.startswith('MA'):
                    is_binary = True
                    device_category = "运动传感器"
                elif device_name.startswith('L0'):
                    is_binary = True
                    device_category = "灯光开关"
                elif device_name.startswith('LS'):
                    is_binary = False  # 修复：LS是光照传感器，连续值
                    device_category = "光照传感器"
                elif device_name.startswith('T'):
                    is_binary = False  # 修复：T是温度传感器，连续值
                    device_category = "温度传感器"
                elif device_name.startswith('BATP'):
                    is_binary = False  # 修复：BATP是电池传感器，连续值
                    device_category = "电池传感器"
                else:
                    is_binary = False  # 默认为连续设备
                    device_category = "其他传感器"
                
                if is_binary:
                    binary_devices.append((device_name, count, device_category))
                else:
                    continuous_devices.append((device_name, count, device_category))
                
                print(f"  {device_name}: {count}个序列 ({device_category})")
            
            print(f"\n--- 设备分类汇总 ---")
            print(f"开关类设备 ({len(binary_devices)}种):")
            total_binary_sequences = 0
            for device, count, category in binary_devices:
                print(f"  {device} ({category}): {count}个序列")
                total_binary_sequences += count
            
            print(f"连续值设备 ({len(continuous_devices)}种):")
            total_continuous_sequences = 0
            for device, count, category in continuous_devices:
                print(f"  {device} ({category}): {count}个序列")
                total_continuous_sequences += count
            
            # 计算采样后的分布
            if sample_limit and sample_limit < len(all_data):
                print(f"\n采样后分布估算 (基于{sample_limit}个序列):")
                binary_ratio = total_binary_sequences / len(all_data) if len(all_data) > 0 else 0
                estimated_binary = int(sample_limit * binary_ratio)
                estimated_continuous = sample_limit - estimated_binary
                print(f"  预计开关类序列: ~{estimated_binary} ({binary_ratio*100:.1f}%)")
                print(f"  预计连续值序列: ~{estimated_continuous} ({(1-binary_ratio)*100:.1f}%)")
            else:
                print(f"\n开关类序列总数: {total_binary_sequences} ({total_binary_sequences/len(all_data)*100:.1f}%)")
                print(f"连续值序列总数: {total_continuous_sequences} ({total_continuous_sequences/len(all_data)*100:.1f}%)")
            
            # ========================================
            # 智能采样：确保包含二值和连续设备
            # ========================================
            if sample_limit is not None and sample_limit < len(all_data):
                print(f"\n=== 智能采样策略 ===")
                
                # 按设备类型分组序列索引（在预采样之前）
                binary_indices = []
                continuous_indices = []
                
                # 遍历所有子集，根据设备名分类
                current_idx = 0
                for subset in dataset[split].subset:
                    if subset in dataset[split].data:
                        parts = subset.split('~')
                        if len(parts) >= 3:
                            device_name = parts[2]
                            subset_data = dataset[split].data[subset]
                            seq_count = len(subset_data['data'])
                            
                            # 判断设备类型 - 修复分类逻辑
                            is_binary = False
                            if device_name.startswith(('Button', 'D00', 'M0', 'MA', 'L0')):
                                is_binary = True
                            elif device_name.startswith(('LS', 'T', 'BATP')):
                                is_binary = False  # 连续设备
                            else:
                                is_binary = True  # 默认为二值设备，保险起见
                            
                            # 分配索引
                            for i in range(seq_count):
                                if is_binary:
                                    binary_indices.append(current_idx + i)
                                else:
                                    continuous_indices.append(current_idx + i)
                            
                            current_idx += seq_count
                
                print(f"原始数据中 - 二值设备序列: {len(binary_indices)}, 连续设备序列: {len(continuous_indices)}")
                
                # 🔍 调试：检查连续设备索引对应的实际设备
                print(f"🔍 调试：检查前10个连续设备索引对应的设备...")
                for i, idx in enumerate(continuous_indices[:10]):
                    current_idx = 0
                    for subset in dataset[split].subset:
                        if subset in dataset[split].data:
                            subset_data = dataset[split].data[subset]
                            seq_count = len(subset_data['data'])
                            if current_idx <= idx < current_idx + seq_count:
                                parts = subset.split('~')
                                device_name = parts[2] if len(parts) >= 3 else "unknown"
                                print(f"  连续设备索引{idx} -> {subset} (设备: {device_name})")
                                break
                            current_idx += seq_count
                
                # 预处理：如果数据量过大，先进行设备级别的预采样
                if len(all_data) > 100000:  # 超过10万条序列时
                    print(f"数据量过大({len(all_data)}条)，进行按设备类型的平衡预采样...")
                    
                    # 分别从二值和连续设备中采样，保持比例
                    pre_sample_size = min(50000, len(all_data))
                    continuous_ratio = len(continuous_indices) / len(all_data)
                    
                    # 确保至少有一些连续设备数据
                    target_continuous = max(int(pre_sample_size * continuous_ratio), min(5000, len(continuous_indices)))
                    target_binary = pre_sample_size - target_continuous
                    
                    print(f"预采样目标: {target_binary}个二值设备 + {target_continuous}个连续设备")
                    
                    # 采样二值设备
                    if target_binary > 0 and len(binary_indices) > 0:
                        sampled_binary = np.random.choice(binary_indices, 
                                                        min(target_binary, len(binary_indices)), 
                                                        replace=False)
                    else:
                        sampled_binary = np.array([], dtype=np.int64)
                    
                    # 采样连续设备
                    if target_continuous > 0 and len(continuous_indices) > 0:
                        sampled_continuous = np.random.choice(continuous_indices, 
                                                            min(target_continuous, len(continuous_indices)), 
                                                            replace=False)
                    else:
                        sampled_continuous = np.array([], dtype=np.int64)
                    
                    # 合并采样结果
                    sampled_binary = np.asarray(sampled_binary, dtype=np.int64)
                    sampled_continuous = np.asarray(sampled_continuous, dtype=np.int64)
                    pre_indices = np.concatenate([sampled_binary, sampled_continuous]).astype(np.int64)
                    np.random.shuffle(pre_indices)  # 打乱顺序
                    
                    all_data = [all_data[int(i)] for i in pre_indices]
                    all_t_start = [all_t_start[int(i)] for i in pre_indices]
                    all_device_name = [all_device_name[int(i)] for i in pre_indices]
                    
                    print(f"预采样完成，剩余{len(all_data)}条序列")
                    
                    # 重新计算预采样后的设备索引
                    binary_indices = []
                    continuous_indices = []
                    for new_idx, orig_idx in enumerate(pre_indices):
                        if orig_idx in sampled_binary:
                            binary_indices.append(new_idx)
                        else:
                            continuous_indices.append(new_idx)
                
                print(f"可用二值设备序列: {len(binary_indices)}")
                print(f"可用连续设备序列: {len(continuous_indices)}")
                
                # 🔍 调试：检查预采样后的连续设备
                print(f"🔍 调试：检查预采样后前10个连续设备...")
                for i, idx in enumerate(continuous_indices[:10]):
                    if idx < len(all_data):
                        # 通过pre_indices找到原始索引
                        orig_idx = pre_indices[idx]
                        current_idx = 0
                        for subset in dataset[split].subset:
                            if subset in dataset[split].data:
                                subset_data = dataset[split].data[subset]
                                seq_count = len(subset_data['data'])
                                if current_idx <= orig_idx < current_idx + seq_count:
                                    parts = subset.split('~')
                                    device_name = parts[2] if len(parts) >= 3 else "unknown"
                                    seq_data = np.array(all_data[idx])
                                    print(f"  预采样后索引{idx} -> {subset} (设备: {device_name}, 长度: {len(seq_data)})")
                                    break
                                current_idx += seq_count
                
                # 只选择连续值设备进行回归训练
                if len(continuous_indices) == 0:
                    print("❌ 错误: 没有找到连续设备数据，无法进行回归训练")
                    raise ValueError("没有连续设备数据可用于回归训练")
                else:
                    print(f"🎯 专注回归训练: 只选择连续值设备")
                    
                    # 过滤连续设备，只保留目标区域有变化的序列
                    valid_continuous_indices = []
                    tm_cfg = cfg.get('timemixer', {}) if isinstance(cfg.get('timemixer', {}), dict) else {}
                    seq_len = int(tm_cfg.get('seq_len', 384))
                    pred_len = int(tm_cfg.get('pred_len', 96))
                    
                    print(f"正在过滤连续设备序列，寻找目标区域有变化的数据...")
                    print(f"序列长度检查: 需要至少{seq_len + pred_len}个点，实际序列长度约1200个点")
                    
                    for idx in continuous_indices:
                        if idx < len(all_data):
                            seq = np.array(all_data[idx])
                            seq_length = len(seq)
                            
                            # 确保序列长度足够
                            if seq_length >= seq_len + pred_len:
                                # 检查目标区域（预测区域）是否有变化
                                target_region = seq[seq_len:seq_len+pred_len]
                                target_std = target_region.std()
                                target_range = target_region.max() - target_region.min()
                                
                                # 降低过滤标准，允许更多数据通过
                                if target_std > 0.001 or target_range > 0.001:
                                    valid_continuous_indices.append(idx)
                            else:
                                # 对于长度不足的序列，使用最后pred_len个点作为目标
                                if seq_length >= pred_len:
                                    target_region = seq[-pred_len:]
                                    target_std = target_region.std()
                                    target_range = target_region.max() - target_region.min()
                                    
                                    if target_std > 0.001 or target_range > 0.001:
                                        valid_continuous_indices.append(idx)
                    
                    print(f"过滤结果: {len(valid_continuous_indices)}/{len(continuous_indices)} 个连续设备序列有有效目标")
                    
                    if len(valid_continuous_indices) == 0:
                        print("❌ 错误: 没有找到目标区域有变化的连续设备数据")
                        print(f"🔍 调试信息: 检查几个连续设备序列的统计...")
                        
                        # 调试：检查前几个连续设备序列
                        for i, idx in enumerate(continuous_indices[:5]):
                            if idx < len(all_data):
                                seq = np.array(all_data[idx])
                                print(f"  序列{i}: 长度={len(seq)}, min={seq.min():.4f}, max={seq.max():.4f}, std={seq.std():.4f}")
                                
                                # 打印前10个和后10个数值
                                print(f"    前10个值: {seq[:10]}")
                                print(f"    后10个值: {seq[-10:]}")
                                
                                if len(seq) >= seq_len + pred_len:
                                    target_region = seq[seq_len:seq_len+pred_len]
                                    print(f"    目标区域: min={target_region.min():.4f}, max={target_region.max():.4f}, std={target_region.std():.4f}")
                                    print(f"    目标区域前10个值: {target_region[:10]}")
                                else:
                                    target_region = seq[-pred_len:]
                                    print(f"    后{pred_len}个点: min={target_region.min():.4f}, max={target_region.max():.4f}, std={target_region.std():.4f}")
                                    print(f"    后{pred_len}个点前10个值: {target_region[:10]}")
                                
                                # 检查对应的设备子集信息
                                # 通过索引找到对应的设备
                                current_idx = 0
                                for subset in dataset[split].subset:
                                    if subset in dataset[split].data:
                                        subset_data = dataset[split].data[subset]
                                        seq_count = len(subset_data['data'])
                                        if current_idx <= idx < current_idx + seq_count:
                                            subset_seq_idx = idx - current_idx
                                            print(f"    来源设备子集: {subset}, 子集内序列索引: {subset_seq_idx}")
                                            break
                                        current_idx += seq_count
                        
                        print("⚠️  将使用所有连续设备数据，即使目标变化很小")
                        valid_continuous_indices = continuous_indices
                    
                    # 只从有效连续设备中采样
                    continuous_sample_size = min(sample_limit, len(valid_continuous_indices))
                    
                    print(f"采样策略: {continuous_sample_size}个有效连续设备 (回归训练)")
                    
                    # 随机采样有效连续设备
                    np.random.shuffle(valid_continuous_indices)
                    selected_indices = valid_continuous_indices[:continuous_sample_size]
                
                # 应用采样
                print(f"最终采样: {len(selected_indices)} 个序列")
                sampled_data = [all_data[i] for i in selected_indices]
                sampled_t_start = [all_t_start[i] for i in selected_indices]
                sampled_device_name = [all_device_name[i] for i in selected_indices]
                
                all_data = sampled_data
                all_t_start = sampled_t_start
                all_device_name = sampled_device_name
                continuous_count = len(selected_indices)
                print(f"✅ 采样结果验证: {continuous_count}个连续设备 (100.0%) - 专注回归训练")
            elif sample_limit is not None:
                # 如果sample_limit >= 总数据量，直接使用全部
                all_data = all_data[:sample_limit]
                all_t_start = all_t_start[:sample_limit]
                all_device_name = all_device_name[:sample_limit]

            # ========================================
            # 采样后：按设备统计分布（你关心的“10个LS是否均衡”）
            # ========================================
            if all_device_name:
                device_counter = Counter(all_device_name)
                total = len(all_device_name)
                print("\n=== 采样后设备分布 (最终) ===")
                for device, cnt in sorted(device_counter.items(), key=lambda x: x[0]):
                    print(f"  {device}: {cnt} ({cnt / total * 100:.2f}%)")
                if len(device_counter) > 1:
                    counts = list(device_counter.values())
                    print(
                        f"设备数: {len(device_counter)} | 期望均匀: {total / len(device_counter):.1f}/设备 | max/min: {max(counts)}/{min(counts)}"
                    )
            
            # 分析每个序列的统计信息
            zero_sequences = 0
            nonzero_sequences = 0
            mixed_sequences = 0
            sequence_stats = []
            
            for i, seq in enumerate(all_data):
                seq_array = np.array(seq)
                nonzero_count = np.count_nonzero(seq_array)
                total_count = len(seq_array)
                nonzero_ratio = nonzero_count / total_count
                seq_std = seq_array.std()
                seq_max = seq_array.max()
                seq_min = seq_array.min()
                
                sequence_stats.append({
                    'nonzero_ratio': nonzero_ratio,
                    'std': seq_std,
                    'max': seq_max,
                    'min': seq_min,
                    'length': total_count
                })
                
                if nonzero_ratio == 0:
                    zero_sequences += 1
                elif nonzero_ratio == 1:
                    nonzero_sequences += 1
                else:
                    mixed_sequences += 1
            
            print(f"全零序列: {zero_sequences} ({zero_sequences/len(all_data)*100:.1f}%)")
            print(f"全非零序列: {nonzero_sequences} ({nonzero_sequences/len(all_data)*100:.1f}%)")
            print(f"混合序列: {mixed_sequences} ({mixed_sequences/len(all_data)*100:.1f}%)")
            
            # 整体统计
            all_nonzero_ratios = [s['nonzero_ratio'] for s in sequence_stats]
            all_stds = [s['std'] for s in sequence_stats]
            all_maxs = [s['max'] for s in sequence_stats]
            
            print(f"非零比例 - 平均: {np.mean(all_nonzero_ratios):.3f}, 中位数: {np.median(all_nonzero_ratios):.3f}")
            print(f"标准差 - 平均: {np.mean(all_stds):.3f}, 中位数: {np.median(all_stds):.3f}")
            print(f"最大值 - 平均: {np.mean(all_maxs):.3f}, 中位数: {np.median(all_maxs):.3f}")
            
            # 显示采样方式
            sample_mode = cfg.get('sample_mode', 'head')
            print(f"采样方式: {sample_mode}")
            if sample_mode == 'random':
                print("随机采样 - 从所有可用序列中随机选择")
            else:
                print("顺序采样 - 取前N个序列")
            print("=" * 50)
            
            # 创建一个简化的数据结构供tokenizer使用
            # 将简单的数值数组转换为tokenizer期望的格式
            formatted_data = []
            for i in range(len(all_data)):
                device_name = all_device_name[i] if i < len(all_device_name) else "unknown"
                
                # 根据设备名称设置功能和类型
                if device_name.startswith('LS'):
                    d_func = 'light'
                    d_type = 'sensor'
                elif device_name.startswith('T'):
                    d_func = 'temperature'
                    d_type = 'sensor'
                else:
                    d_func = 'unknown'
                    d_type = 'sensor'
                
                # t_start是数组索引，需要转换为时间戳
                start_timestamp = pd.Timestamp('2015-01-01') + pd.Timedelta(seconds=all_t_start[i] * 300)
                data_dict = {
                    'd_value': all_data[i].tolist() if hasattr(all_data[i], 'tolist') else all_data[i],
                    'ts': pd.date_range(start=start_timestamp, periods=len(all_data[i]), freq='300s'),
                    'd_name': [device_name] * len(all_data[i]),
                    'd_func': [d_func] * len(all_data[i]),
                    'd_type': [d_type] * len(all_data[i])
                }
                formatted_data.append(data_dict)
            
            # 创建HuggingFace Dataset格式
            # 将t_start索引转换为时间戳
            formatted_t_start = []
            for t_idx in all_t_start:
                formatted_t_start.append(pd.Timestamp('2015-01-01') + pd.Timedelta(seconds=t_idx * 300))
            
            dataset_dict = {'data': formatted_data, 't_start': formatted_t_start}
            processed_dataset[split] = Dataset.from_dict(dataset_dict)
            processed_dataset[split] = processed_dataset[split].map(
                preprocess_function,
                batched=True,
                num_proc=map_num_proc,
                load_from_cache_file=False,
                desc='Preprocess dataset',
                remove_columns=['t_start'],
                batch_size=map_batch_size,
            )
        else:
            # 原有的处理逻辑
            data = defaultdict(list)
            for subset in dataset[split].subset:
                for k in dataset[split].data[subset]:
                    data[k].extend(dataset[split].data[subset][k])
            processed_dataset[split] = Dataset.from_dict(data)
            processed_dataset[split] = processed_dataset[split].map(
                preprocess_function,
                batched=True,
                num_proc=map_num_proc,
                load_from_cache_file=False,
                desc='Preprocess dataset',
                remove_columns=['t_start'],
                batch_size=map_batch_size,
            )

    cfg['data_size'] = {k: len(processed_dataset[k]) for k in processed_dataset}
    if 'num_epochs' in cfg:
        cfg['num_steps'] = int(np.ceil(len(processed_dataset['train']) / cfg['batch_size'])) * cfg['num_epochs']
        cfg['eval_period'] = int(np.ceil(len(processed_dataset['train']) / cfg['batch_size']))
        cfg[cfg['tag']]['optimizer']['num_steps'] = cfg['num_steps']

    # 预处理完成后，如需缓存，则保存到磁盘
    if save_cache:
        print(f"Saving processed dataset to cache: {cache_dir}")
        os.makedirs(cache_dir, exist_ok=True)
        for split in processed_dataset:
            processed_dataset[split].save_to_disk(os.path.join(cache_dir, split))
    return processed_dataset
