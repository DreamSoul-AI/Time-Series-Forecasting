import argparse
import datetime
import os
import shutil
import time
import torch
import torch.backends.cudnn as cudnn
import numpy as np
from config import cfg, process_args
from dataset import make_dataset, make_data_loader, process_dataset
from metric import make_logger
from model import make_model, make_optimizer, make_scheduler
from module import check, resume, to_device, process_control

cudnn.benchmark = True
parser = argparse.ArgumentParser(description='cfg')
for k in cfg:
    exec('parser.add_argument(\'--{0}\', default=cfg[\'{0}\'], type=type(cfg[\'{0}\']))'.format(k))
parser.add_argument('--control_name', default=
                    None, type=str)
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
    
    # -------------------------
    # 训练配置
    # -------------------------
    # batch_size 不再强制为 1，优先使用配置中的值
    if 'batch_size' not in cfg:
        cfg['batch_size'] = 1
    # 梯度累积步数（有效 batch = batch_size * accum_steps）
    if 'accum_steps' not in cfg:
        cfg['accum_steps'] = 1
    # 梯度裁剪阈值（None 或 <=0 表示不裁剪）
    if 'grad_clip' not in cfg:
        cfg['grad_clip'] = 1.0
    # 每隔多少个 iteration 打印一次 batch 级别的 loss，默认为 20（减少打印频率）
    if 'debug_print_period' not in cfg:
        cfg['debug_print_period'] = 20
    
    cfg['path'] = os.path.join('output', 'exp')
    cfg['tag_path'] = os.path.join(cfg['path'], cfg['tag'])
    cfg['checkpoint_path'] = os.path.join(cfg['tag_path'], 'checkpoint')
    cfg['best_path'] = os.path.join(cfg['tag_path'], 'best')
    cfg['logger_path'] = os.path.join('output', 'logger', 'train', 'runs', cfg['tag'])
    cfg['tokenizer_path'] = os.path.join(cfg['path'], 'tokenizer')
    # print(cfg['subset_name'])
    # exit()
    
    # -------------------------
    # 任务配置：三天输入，预测一天
    # SmartHome 采样频率为 300s(5分钟) => 1天=288步
    # -------------------------
    steps_per_day = int(24 * 60 / 5)  # 288
    desired_seq_len = 3 * steps_per_day   # 864
    desired_pred_len = 1 * steps_per_day  # 288

    # TimeMixer 工厂函数实际读取的是 cfg['timemixer']（全局 cfg）
    cfg['timemixer'] = {
        'hidden_size': 128,
        'seq_len': desired_seq_len,
        'pred_len': desired_pred_len,
    }
    cfg['data_shape'] = (cfg['batch_size'], desired_seq_len, 3)
    cfg['target_size'] = 1
    cfg['required_raw_seq_len'] = desired_seq_len + desired_pred_len

    # tokenizer 输出长度必须 >= seq_len + pred_len（否则目标会被截掉）
    # SmartHome 每条 raw 序列为 1200 点，Tokenizer 会额外在开头加一个 0 => 1201
    cfg['max_length'] = int(cfg.get('max_length', 1201))
    if cfg['max_length'] < 1201:
        cfg['max_length'] = 1201

    # 🔧 修复：使用连续设备进行测试
    print("🔧 使用修复后的数据进行训练测试...")
    dataset = make_dataset(cfg['data_name'], 'hh105-2015-LS019~LS015~LS007~LS014~LS004~LS016~LS020~LS017~LS018~LS011')  # 10个LS设备
    
    # 加载tokenizer并处理数据集
    # 设置必要的配置项
    if 'max_length' not in cfg:
        cfg['max_length'] = 1201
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
        if np.mean(seq_length_stats) >= 1000:
            print(f"\n✅ 序列长度充足: 平均{np.mean(seq_length_stats):.0f}个点，适合TimeMixer训练")
        else:
            print(f"\n⚠️  序列长度不足: 平均{np.mean(seq_length_stats):.0f}个点，可能影响训练效果")
            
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
            'lr': 1e-5,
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

    # 强制覆盖学习率（避免被其他默认值或恢复逻辑覆盖）
    cfg[cfg['tag']]['optimizer']['lr'] = 1e-5
    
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
    
    # 兼容旧字段：若其他地方依赖 cfg['lstm']，同步更新
    cfg['lstm'] = {
        'hidden_size': 128,
        'num_layers': 2,
        'seq_len': desired_seq_len,
        'label_len': desired_pred_len,
        'pred_len': desired_pred_len,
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
            'seq_len': desired_seq_len,
            'pred_len': desired_pred_len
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

    data_loader = make_data_loader(dataset, cfg[cfg['tag']]['optimizer']['batch_size'], cfg['num_steps'],
                                   cfg['step'], cfg['step_period'], cfg['pin_memory'], cfg['num_workers'],
                                   cfg['collate_mode'], cfg['seed'])
    while cfg['step'] < cfg['num_steps']:
        # 每个epoch重新创建迭代器，避免DataLoader迭代器耗尽导致后续epoch不再训练
        data_iterator = enumerate(data_loader['train'])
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
    accum_steps = int(cfg.get('accum_steps', 1))
    grad_clip = float(cfg.get('grad_clip', 0.0))
    scheduler_name = cfg.get(cfg['tag'], {}).get('optimizer', {}).get('scheduler_name', '')
    with logger.profiler:
        for i, input in data_loader:
            if i % accum_steps == 0 and cfg['profile']:
                logger.profiler.step()
            input_size = input['data'].size(0)
            input = to_device(input, cfg['device'])
            output = model(input)
            loss = output['loss'] / max(accum_steps, 1)
            loss.backward()
            if (i + 1) % accum_steps == 0:
                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                if scheduler_name == 'ReduceLROnPlateau':
                    scheduler.step(float(output['loss'].item()))
                else:
                    scheduler.step()
                optimizer.zero_grad()
            # ------------- Debug: 打印一次样本、预测、形状 -------------
            if cfg['step'] == 0 and i == 0:
                print("🔍 首个样本调试信息:")
                print(f"Input data shape: {input['data'].shape}")
                print(f"Target shape: {output['target'].shape}")
                print(f"Prediction shape: {output['predicted_steps'].shape}")
                target_series = output['target'][0, :, 0].detach().cpu()
                pred_series = output['predicted_steps'][0, :, 0].detach().cpu()
                print(f"Target sample (first 20): {target_series[:20]}")
                print(f"Target sample (last 20):  {target_series[-20:]}")
                print(f"Pred sample (first 20):   {pred_series[:20]}")
                print(f"Pred sample (last 20):    {pred_series[-20:]}")

                nonzero_idx = (target_series != 0).nonzero(as_tuple=False).flatten()
                nonzero_count = int(nonzero_idx.numel())
                total_count = int(target_series.numel())
                print(f"Target非零点数: {nonzero_count}/{total_count} ({(nonzero_count / max(total_count, 1)):.2%})")
                if nonzero_count > 0:
                    head_k = min(20, nonzero_count)
                    head_idx = nonzero_idx[:head_k]
                    head_vals = target_series[head_idx]
                    print(f"Target非零索引(前{head_k}): {head_idx.tolist()}")
                    print(f"Target非零值(前{head_k}):   {head_vals.tolist()}")
                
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
            if idx % max(int(cfg['eval_period'] * cfg['log_interval']), 1) == 0 and (i + 1) % accum_steps == 0:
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
            if (i + 1) % accum_steps == 0:
                cfg['step'] += 1
            if (idx + 1) % cfg['eval_period'] == 0 and (i + 1) % accum_steps == 0:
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
