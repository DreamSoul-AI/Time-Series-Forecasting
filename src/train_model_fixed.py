import argparse
import datetime
import os
import shutil
import time
import torch
import torch.backends.cudnn as cudnn
import numpy as np
from config import cfg, process_args
from dataset import make_dataset, make_data_loader, process_dataset, make_data_collate
from metric import make_logger
from model import make_model, make_optimizer, make_scheduler
from module import check, resume, to_device, process_control

cudnn.benchmark = True
parser = argparse.ArgumentParser(description='cfg')
for k in cfg:
    exec('parser.add_argument(\'--{0}\', default=cfg[\'{0}\'], type=type(cfg[\'{0}\']))'.format(k))
parser.add_argument('--control_name', default=None, type=str)
args = vars(parser.parse_args())
process_args(args)


def main():
    seeds = list(range(cfg['init_seed'], cfg['init_seed'] + cfg['num_experiments']))
    for i in range(cfg['num_experiments']):
        tag_list = [str(seeds[i]), cfg['control_name']]
        cfg['tag'] = '_'.join([x for x in tag_list if x])
        process_control()
        print('Experiment: {}'.format(cfg['tag']))
        runExperiment()
    return


def runExperiment():
    cfg['seed'] = int(cfg['tag'].split('_')[0])
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed(cfg['seed'])
    
    # 自动检测可用设备
    if cfg['device'] == 'cuda' and not torch.cuda.is_available():
        print("CUDA不可用，使用CPU")
        cfg['device'] = 'cpu'
    else:
        print(f"使用设备: {cfg['device']}")
    
    # 添加内存优化选项
    if cfg['device'] == 'cuda':
        # 启用内存优化
        torch.cuda.empty_cache()
        # 设置PyTorch环境变量以避免内存碎片
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # -------------------------
    # 调试配置
    # -------------------------
    # 1. 设定较小的批次大小，避免GPU内存不足
    if 'batch_size' not in cfg:
        cfg['batch_size'] = 32  # 默认值
    
    # 检测可用GPU内存，自动调整batch_size
    if cfg['device'] == 'cuda' and torch.cuda.is_available():
        try:
            # 获取GPU内存信息
            free_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
            print(f"GPU总内存: {free_mem:.2f}GB")
            
            # 根据内存大小调整batch_size
            if free_mem < 6:  # 小于6GB的GPU
                old_batch = cfg['batch_size']
                cfg['batch_size'] = min(cfg['batch_size'], 32)  # 最大32
                print(f"⚠️ GPU内存较小，自动调整batch_size: {old_batch} -> {cfg['batch_size']}")
            
            # 尝试进一步降低
            if free_mem < 4.5:  # 4GB级别的GPU
                old_batch = cfg['batch_size']
                cfg['batch_size'] = min(cfg['batch_size'], 8)  # 最大8，更保守
                print(f"⚠️ GPU内存紧张，进一步调整batch_size: {old_batch} -> {cfg['batch_size']}")
        except Exception as e:
            print(f"获取GPU信息失败，使用默认batch_size={cfg['batch_size']}")
    
    print(f"🔢 当前批次大小: {cfg['batch_size']}")
    # 2. 每隔多少个 iteration 打印一次 batch 级别的 loss，默认为 20（减少打印频率）
    if 'debug_print_period' not in cfg:
        cfg['debug_print_period'] = 20
    
    cfg['path'] = os.path.join('output', 'exp')
    cfg['tag_path'] = os.path.join(cfg['path'], cfg['tag'])
    cfg['checkpoint_path'] = os.path.join(cfg['tag_path'], 'checkpoint')
    cfg['best_path'] = os.path.join(cfg['tag_path'], 'best')
    cfg['logger_path'] = os.path.join('output', 'logger', 'train', 'runs', cfg['tag'])
    cfg['tokenizer_path'] = os.path.join(cfg['path'], 'tokenizer')
    
    # 使用两个设备作为训练子集（注意：使用~分隔多个设备，分别作为独立子集参与训练）
    merged_subset = 'hh105-2015-LS001~LS002'
    print(f"🔧 使用多设备子集进行训练: {merged_subset}")
    
    # 直接处理数据集，不需要单独运行make_dataset.py
    dataset = make_dataset(cfg['data_name'], merged_subset)
    
    # 加载tokenizer并处理数据集
    # 设置必要的配置项
    if 'max_length' not in cfg:
        cfg['max_length'] = 'longest'  # 或者设置一个具体的值如512
    if 'batch_size' not in cfg:
        cfg['batch_size'] = 32
    if 'num_epochs' not in cfg:
        cfg['num_epochs'] = 10  # 改为1个epoch
    if 'collate_mode' not in cfg:
        cfg['collate_mode'] = 'dict'
    if 'step_period' not in cfg:
        cfg['step_period'] = 1
        
    tokenizer = resume(os.path.join(cfg['tokenizer_path']))[cfg['data_name']]
    # 在处理数据集之前 batch_size 已经被设为 1，process_dataset 会基于该值计算 num_steps 和 eval_period
    dataset = process_dataset(dataset, tokenizer)
    
    # ========================================
    # 在训练前进行数据集分析
    # ========================================
    print("\n" + "="*60)
    print("📊 修复后数据集分析报告")
    print("="*60)
    
    # 分析训练集
    if 'train' in dataset:
        train_size = len(dataset['train'])
        print(f"训练集大小: {train_size} 个样本")
        
        # 简单显示训练集大小
        if len(dataset['train']) > 0:
            print(f"训练集样本数: {len(dataset['train'])}")
        
        # 随机采样一些数据进行分析
        sample_indices = np.random.choice(min(train_size, 100), min(train_size, 50), replace=False)
        
        value_stats = {"zero_samples": 0, "nonzero_samples": 0, "mixed_samples": 0}
        seq_length_stats = []
        
        print(f"\n分析前{len(sample_indices)}个样本的特征...")
        for idx in sample_indices:
            sample = dataset['train'][int(idx)]  # 转换为Python int
            data_tensor = sample['data']  # [seq_len, features]
            
            # 记录序列长度
            seq_length_stats.append(len(data_tensor))
            
            # 分析数值特征（第2列，索引1）
            # 处理不同的数据格式
            if hasattr(data_tensor, 'numpy'):  # torch.Tensor
                values = data_tensor[:, 1].numpy()
            elif isinstance(data_tensor, np.ndarray):  # numpy array
                values = data_tensor[:, 1]
            else:  # list or other
                values = np.array(data_tensor)[:, 1]
            
            # 统计数值分布
            nonzero_count = np.count_nonzero(values)
            total_count = len(values)
            nonzero_ratio = nonzero_count / total_count
            
            if nonzero_ratio == 0:
                value_stats["zero_samples"] += 1
            elif nonzero_ratio == 1:
                value_stats["nonzero_samples"] += 1
            else:
                value_stats["mixed_samples"] += 1
        
        # 显示统计结果
        total_analyzed = len(sample_indices)
        print(f"\n📈 修复后样本分析结果 (基于{total_analyzed}个样本):")
        print(f"  📏 平均序列长度: {np.mean(seq_length_stats):.0f} 个点")
        print(f"  📏 序列长度范围: {np.min(seq_length_stats)}-{np.max(seq_length_stats)} 个点")
        
        print(f"\n📋 数值分布:")
        print(f"  ⚫ 全零样本: {value_stats['zero_samples']} ({value_stats['zero_samples']/total_analyzed*100:.1f}%)")
        print(f"  ⚪ 全非零样本: {value_stats['nonzero_samples']} ({value_stats['nonzero_samples']/total_analyzed*100:.1f}%)")
        print(f"  🔘 混合样本: {value_stats['mixed_samples']} ({value_stats['mixed_samples']/total_analyzed*100:.1f}%)")
        
        # 预测训练效果
        required_len = cfg.get('lstm', {}).get('seq_len', 384) + cfg.get('lstm', {}).get('pred_len', 96)
        if np.mean(seq_length_stats) >= required_len:
            print(f"\n✅ 序列长度充足: 平均{np.mean(seq_length_stats):.0f}个点 ≥ 需求{required_len}，适合TimeMixer训练")
        else:
            print(f"\n⚠️  序列长度略短: 平均{np.mean(seq_length_stats):.0f}个点 < 需求{required_len}，可能影响训练效果")
            
        if value_stats['mixed_samples'] > total_analyzed * 0.5:
            print(f"✅ 数据变化丰富: {value_stats['mixed_samples']/total_analyzed*100:.1f}%的样本有变化，适合时间序列预测")
        else:
            print(f"⚠️  数据变化较少: 可能影响预测效果")
    
    if 'test' in dataset:
        test_size = len(dataset['test'])
        print(f"\n测试集大小: {test_size} 个样本")
    
    print("="*60)
    print("开始模型训练...")
    print(f"训练配置: {cfg['num_epochs']}个epoch, 共{cfg['num_steps']}步, 每{cfg['eval_period']}步评估一次")
    print("="*60 + "\n")
    
    # 设置默认的优化器配置
    if cfg['tag'] not in cfg:
        cfg[cfg['tag']] = {}
    if 'optimizer' not in cfg[cfg['tag']]:
        cfg[cfg['tag']]['optimizer'] = {
            'lr': 0.001,
            'batch_size': {'train': cfg['batch_size'], 'test': cfg['batch_size']},
            'step_size': 10,
            'gamma': 0.1,
            'momentum': 0.9,
            'weight_decay': 0.0001,
            'betas': (0.9, 0.999),
            'optimizer_name': 'Adam',
            'scheduler_name': 'StepLR',
            'factor': 0.1,
            'nesterov': False
        }
    
    # 设置模型配置
    if 'model' not in cfg:
        cfg['model'] = {
            'name': 'timemixer',   # 使用 TimeMixer
            'input_dim': 3,
            'hidden_dim': 128,
            'num_layers': 2,
            'output_dim': 1,
            'dropout': 0.1
        }
    
    # 添加所需的配置
    cfg['data_shape'] = (cfg['batch_size'], 384, 3)  # 批次大小、序列长度、特征维度
    cfg['target_size'] = 1  # 预测目标维度
    
    if 'lstm' not in cfg:
        cfg['lstm'] = {
            'hidden_size': 128,
            'num_layers': 2,
            'seq_len': 384,    # 输入序列长度
            'label_len': 96,   # 标签长度
            'pred_len': 96     # 预测长度
        }
    
    # 确保模型配置中包含必要的参数
    if 'model' not in cfg:
        cfg['model'] = {
            'name': 'timemixer',
            'input_dim': 3,
            'hidden_dim': 128,
            'num_layers': 2,
            'output_dim': 1,
            'dropout': 0.1,
            'seq_len': 384,
            'pred_len': 96
        }
    
    # 确保优化器里 batch_size 与全局保持一致
    cfg[cfg['tag']]['optimizer']['batch_size'] = {'train': cfg['batch_size'], 'test': cfg['batch_size']}
    
    result = resume(cfg['checkpoint_path'], resume_mode=cfg['resume_mode'])
    if result is None:
        cfg['step'] = 0
        model = make_model(cfg['model']).to(cfg['device'])
        optimizer = make_optimizer(model.parameters(), cfg[cfg['tag']]['optimizer'])
        scheduler = make_scheduler(optimizer, cfg[cfg['tag']]['optimizer'])
        logger = make_logger(cfg['logger_path'], data_name=cfg['data_name'])
    else:
        cfg['step'] = result['cfg']['step']
        model = make_model(cfg['model']).to(cfg['device'])
        optimizer = make_optimizer(model.parameters(), cfg[cfg['tag']]['optimizer'])
        scheduler = make_scheduler(optimizer, cfg[cfg['tag']]['optimizer'])
        logger = make_logger(cfg['logger_path'], data_name=cfg['data_name'])
        model.load_state_dict(result['model'])
        optimizer.load_state_dict(result['optimizer'])
        scheduler.load_state_dict(result['scheduler'])
        logger.load_state_dict(result['logger'])
        logger.reset()

    # ===== 自定义"同批包含两设备"的采样器与 DataLoader =====
    from torch.utils.data import DataLoader
    from collections import defaultdict
    
    def build_dual_device_batch_indices(dataset_split, batch_size):
        # 将索引按 device_id 分桶
        buckets = defaultdict(list)
        for idx in range(len(dataset_split)):
            did = dataset_split[idx]['device_id']
            # device_id 可能是 list
            if isinstance(did, (list, tuple)):
                did = did[0] if len(did) > 0 else 0
            buckets[int(did)].append(idx)
        
        # 只保留 LS001(1) 与 LS002(2)
        ls001 = buckets.get(1, [])
        ls002 = buckets.get(2, [])
        
        if len(ls001) == 0 or len(ls002) == 0:
            print("⚠️ 警告: 无法构建双设备batch（某一设备无样本）。将回退到普通打乱采样。")
            return None
        
        # 循环取样，尽量每批 50/50
        half = batch_size // 2
        ptr1, ptr2 = 0, 0
        batches = []
        max_len = max(len(ls001), len(ls002))
        while ptr1 < max_len or ptr2 < max_len:
            cur = []
            for _ in range(half):
                cur.append(ls001[ptr1 % len(ls001)])
                ptr1 += 1
            for _ in range(batch_size - len(cur)):
                cur.append(ls002[ptr2 % len(ls002)])
                ptr2 += 1
            batches.append(cur)
            if len(batches) * batch_size >= len(dataset_split):
                break
        return batches
    
    train_batches = build_dual_device_batch_indices(dataset['train'], cfg['batch_size'])
    if train_batches is not None:
        train_loader = DataLoader(dataset=dataset['train'], batch_sampler=train_batches,
                                  collate_fn=make_data_collate(cfg['collate_mode']), pin_memory=cfg['pin_memory'],
                                  num_workers=cfg['num_workers'])
        data_loader = {'train': train_loader,
                      'test': make_data_loader(dataset, cfg[cfg['tag']]['optimizer']['batch_size'], cfg['num_steps'],
                                                 cfg['step'], cfg['step_period'], cfg['pin_memory'], cfg['num_workers'],
                                                 cfg['collate_mode'], cfg['seed'])['test']}
    else:
        data_loader = make_data_loader(dataset, cfg[cfg['tag']]['optimizer']['batch_size'], cfg['num_steps'],
                                      cfg['step'], cfg['step_period'], cfg['pin_memory'], cfg['num_workers'],
                                      cfg['collate_mode'], cfg['seed'])
    
    # 训练开始前，抓取一个batch做检查
    first_batch = next(iter(data_loader['train']))
    first_batch_device_ids = first_batch.get('device_id', None)
    if first_batch_device_ids is not None:
        first_batch_device_ids = first_batch_device_ids if isinstance(first_batch_device_ids, torch.Tensor) else torch.tensor(first_batch_device_ids)
        unique_ids, counts = torch.unique(first_batch_device_ids, return_counts=True)
        print("🔍 Batch设备构成:", {int(k.item()): int(v.item()) for k, v in zip(unique_ids, counts)})
    else:
        print("🔍 Batch设备构成: 无device_id信息")
    
    # 打一次前向得到loss（使用已构建/恢复的模型）
    model.train(True)
    input_probe = to_device(first_batch, cfg['device'])
    with torch.no_grad():
        out_probe = model(input_probe)
        print(f"🔍 预检查Loss: {out_probe['loss'].item():.6f}")
    
    data_iterator = enumerate(data_loader['train'])
    while cfg['step'] < cfg['num_steps']:
        train(data_iterator, model, optimizer, scheduler, logger)
        test(data_loader['test'], model, logger)
        result = {'cfg': cfg, 'model': model.state_dict(),
                  'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                  'logger': logger.state_dict()}
        check(result, cfg['checkpoint_path'])
        if logger.compare('test'):
            shutil.copytree(cfg['checkpoint_path'], cfg['best_path'], dirs_exist_ok=True)
        logger.reset()
    return


def train(data_loader, model, optimizer, scheduler, logger):
    model.train(True)
    start_time = time.time()
    with logger.profiler:
        for i, input in data_loader:
            if i % cfg['step_period'] == 0 and cfg['profile']:
                logger.profiler.step()
            input_size = input['data'].size(0)
            input = to_device(input, cfg['device'])
            output = model(input)
            loss = 1 / cfg['step_period'] * output['loss']
            loss.backward()
            if (i + 1) % cfg['step_period'] == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            # ------------- Debug: 打印一次样本、预测、形状 -------------
            if cfg['step'] == 0 and i == 0:
                print("🔍 首个样本调试信息:")
                print(f"Input data shape: {input['data'].shape}")
                print(f"Target shape: {output['target'].shape}")
                print(f"Prediction shape: {output['predicted_steps'].shape}")
                print(f"Target sample (first 5): {output['target'][0, :5, 0]}")
                print(f"Pred sample (first 5): {output['predicted_steps'][0, :5, 0]}")
                
                # 检查目标统计
                target_std = output['target'][0].std().item()
                target_range = (output['target'][0].max() - output['target'][0].min()).item()
                target_nonzero = (output['target'][0] != 0).float().mean().item()
                print(f"Target统计: std={target_std:.6f}, range={target_range:.6f}, 非零比例={target_nonzero:.2%}")
                
                # 检查输入序列统计
                input_values = input['data'][0, :, 1]  # 输入序列的数值列
                input_std = input_values.std().item()
                input_range = (input_values.max() - input_values.min()).item()
                input_nonzero = (input_values != 0).float().mean().item()
                print(f"Input统计: std={input_std:.6f}, range={input_range:.6f}, 非零比例={input_nonzero:.2%}")

            # 仅第一个batch显示训练信息
            if i == 0 and cfg['step'] % 5 == 0:  # 每5个epoch只显示一次第一个batch的信息
                # 计算额外的评估指标
                mae = torch.mean(torch.abs(output['predicted_steps'] - output['target'])).item()
                rmse = torch.sqrt(torch.mean((output['predicted_steps'] - output['target'])**2)).item()
                target_nonzero = (output['target'] != 0).float().mean().item()
                
                # 显示双重损失信息
                total_loss = output['loss'].item()
                reg_loss = output.get('regression_loss', torch.tensor(0)).item()
                cls_loss = output.get('classification_loss', torch.tensor(0)).item()
                
                print(f"[Epoch {cfg['step']//cfg['eval_period']+1}, Batch 0] Loss: {total_loss:.4f} (Reg: {reg_loss:.4f}, Cls: {cls_loss:.4f})")
                print(f"[Epoch {cfg['step']//cfg['eval_period']+1}, Batch 0] MAE: {mae:.4f} | RMSE: {rmse:.4f} | 非零: {target_nonzero:.1%}")
                
                # 显示分类准确率
                if 'predicted_cls' in output:
                    pred_cls = (output['predicted_cls'] > 0.5).float()
                    cls_accuracy = (pred_cls == output['target_cls']).float().mean().item()
                    print(f"[Epoch {cfg['step']//cfg['eval_period']+1}, Batch 0] 分类准确率: {cls_accuracy:.1%}")
                    print("---")

            evaluation = logger.evaluate('train', 'batch', input, output)
            logger.append(evaluation, 'train', n=input_size)
            idx = cfg['step'] % cfg['eval_period']
            if idx % max(int(cfg['eval_period'] * cfg['log_interval']), 1) == 0 and (i + 1) % cfg['step_period'] == 0:
                step_time = (time.time() - start_time) / (idx + 1)
                lr = optimizer.param_groups[0]['lr']
                epoch_finished_time = datetime.timedelta(
                    seconds=round((cfg['eval_period'] - (idx + 1)) * step_time))
                exp_finished_time = datetime.timedelta(
                    seconds=round((cfg['num_steps'] - (cfg['step'] + 1)) * step_time))
                info = {'info': ['Model: {}'.format(cfg['tag']),
                                 'Train Epoch: {}({:.0f}%)'.format((cfg['step'] // cfg['eval_period']) + 1,
                                                                   100. * idx / cfg['eval_period']),
                                 'Learning rate: {:.6f}'.format(lr),
                                 'Epoch Finished Time: {}'.format(epoch_finished_time),
                                 'Experiment Finished Time: {}'.format(exp_finished_time)]}
                logger.append(info, 'train')
                print(logger.write('train'))
            if (i + 1) % cfg['step_period'] == 0:
                cfg['step'] += 1
            if (idx + 1) % cfg['eval_period'] == 0 and (i + 1) % cfg['step_period'] == 0:
                break

            # -------------------------
            # 打印 batch loss 以便实时观察（简化版）
            # -------------------------
            if (i + 1) % cfg['debug_print_period'] == 0:
                print(f"E{cfg['step']//cfg['eval_period']+1}.{i+1:03d} Loss: {output['loss'].item():.4f}")
    return


def test(data_loader, model, logger):
    with torch.no_grad():
        model.train(False)
        for i, input in enumerate(data_loader):
            input_size = input['data'].size(0)
            input = to_device(input, cfg['device'])
            output = model(input)
            # 测试阶段减少打印信息
            if i == 0 and cfg['step'] % 5 == 0:  # 每5个epoch只显示一次
                print(f"测试中: 损失={output['loss'].item():.4f}")
            evaluation = logger.evaluate('test', 'batch', input, output)
            logger.append(evaluation, 'test', input_size)
        evaluation = logger.evaluate('test', 'full', None, None)
        logger.append(evaluation, 'test', input_size)
        info = {'info': ['Model: {}'.format(cfg['tag']),
                         'Test Epoch: {}({:.0f}%)'.format(cfg['step'] // cfg['eval_period'], 100.)]}
        logger.append(info, 'test')
        print(logger.write('test'))
        logger.save(True)
    return


if __name__ == "__main__":
    main() 