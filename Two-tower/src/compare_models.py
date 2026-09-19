#!/usr/bin/env python3
"""
模型对比分析脚本
对比 Dual-Tower 和 TimeMixer 两个模型的训练结果

使用方法:
    python compare_models.py [--dual_tower DIR] [--timemixer DIR] [--output OUTPUT]
"""

import os
import sys
import json
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser(description='模型对比分析')
    parser.add_argument('--dual_tower', type=str,
                       default='/root/Smart-Home-Assistant-pushu/Two-tower/src/18ls',
                       help='Dual-Tower 训练结果目录')
    parser.add_argument('--timemixer', type=str,
                       default='/root/Smart-Home-Assistant-pushu/Two-tower/src/timemixer_18ls',
                       help='TimeMixer 训练结果目录')
    parser.add_argument('--output', type=str,
                       default='/root/Smart-Home-Assistant-pushu/Two-tower/src/comparison',
                       help='对比结果输出目录')
    return parser.parse_args()

def load_history(dir_path):
    """加载训练历史"""
    csv_path = Path(dir_path) / 'training_history.csv'
    json_path = Path(dir_path) / 'training_history.json'
    
    if csv_path.exists():
        return pd.read_csv(csv_path)
    elif json_path.exists():
        with open(json_path, 'r') as f:
            data = json.load(f)
        return pd.DataFrame(data['epochs'])
    else:
        raise FileNotFoundError(f"找不到训练历史文件: {dir_path}")

def load_summary(dir_path):
    """加载训练摘要"""
    json_path = Path(dir_path) / 'training_summary.json'
    config_path = Path(dir_path) / 'model_config.json'
    
    summary = {}
    
    # 首先加载 training_summary.json
    if json_path.exists():
        with open(json_path, 'r') as f:
            summary = json.load(f)
    
    # 然后从 model_config.json 获取参数量并合并
    if config_path.exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
            # 如果 total_params 在配置中且不在 summary 中，添加它
            if 'total_params' in config and 'total_params' not in summary:
                summary['total_params'] = config['total_params']
    
    return summary

def plot_comparison(tm_history, dt_history, tm_summary, dt_summary, output_dir):
    """绘制详细的对比图"""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 合并两个模型的历史数据
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 颜色设置
    tm_color = '#2E86AB'  # 蓝色
    dt_color = '#E94F37'  # 红色
    
    # 1. Train Loss 对比
    ax1 = axes[0, 0]
    ax1.plot(dt_history['epoch'], dt_history['train_loss'], 
             color=dt_color, linewidth=2, marker='o', markersize=4, label='Dual-Tower')
    ax1.plot(tm_history['epoch'], tm_history['train_loss'], 
             color=tm_color, linewidth=2, marker='s', markersize=4, label='TimeMixer')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Train Loss (MSE)', fontsize=11)
    ax1.set_title('Train Loss Comparison', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # 2. Validation Loss 对比
    ax2 = axes[0, 1]
    ax2.plot(dt_history['epoch'], dt_history['val_loss'], 
             color=dt_color, linewidth=2, marker='o', markersize=4, label='Dual-Tower')
    ax2.plot(tm_history['epoch'], tm_history['val_loss'], 
             color=tm_color, linewidth=2, marker='s', markersize=4, label='TimeMixer')
    
    # 标记最佳点
    dt_best_epoch = dt_history.loc[dt_history['val_loss'].idxmin(), 'epoch']
    dt_best_val = dt_history['val_loss'].min()
    tm_best_epoch = tm_history.loc[tm_history['val_loss'].idxmin(), 'epoch']
    tm_best_val = tm_history['val_loss'].min()
    
    ax2.axvline(x=dt_best_epoch, color=dt_color, linestyle='--', alpha=0.5)
    ax2.axvline(x=tm_best_epoch, color=tm_color, linestyle='--', alpha=0.5)
    ax2.scatter([dt_best_epoch], [dt_best_val], color=dt_color, s=100, zorder=5, marker='*')
    ax2.scatter([tm_best_epoch], [tm_best_val], color=tm_color, s=100, zorder=5, marker='*')
    
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Validation Loss (MSE)', fontsize=11)
    ax2.set_title('Validation Loss Comparison', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. 过拟合检测 (Val/Train Ratio)
    ax3 = axes[0, 2]
    dt_ratios = dt_history['val_loss'] / dt_history['train_loss']
    tm_ratios = tm_history['val_loss'] / tm_history['train_loss']
    
    ax3.plot(dt_history['epoch'], dt_ratios, 
             color=dt_color, linewidth=2, marker='o', markersize=4, label='Dual-Tower')
    ax3.plot(tm_history['epoch'], tm_ratios, 
             color=tm_color, linewidth=2, marker='s', markersize=4, label='TimeMixer')
    ax3.axhline(y=1.0, color='green', linestyle='--', linewidth=2, label='Perfect Fit (1.0)')
    ax3.fill_between(dt_history['epoch'], 1.0, dt_ratios, 
                     where=(dt_ratios > 1.0), alpha=0.2, color=dt_color)
    ax3.fill_between(tm_history['epoch'], 1.0, tm_ratios, 
                     where=(tm_ratios > 1.0), alpha=0.2, color=tm_color)
    
    ax3.set_xlabel('Epoch', fontsize=11)
    ax3.set_ylabel('Val/Train Ratio', fontsize=11)
    ax3.set_title('Overfitting Detection', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim([0.9, max(dt_ratios.max(), tm_ratios.max()) * 1.1])
    
    # 4. Loss 差距 (Val - Train)
    ax4 = axes[1, 0]
    dt_gap = dt_history['val_loss'] - dt_history['train_loss']
    tm_gap = tm_history['val_loss'] - tm_history['train_loss']
    
    ax4.plot(dt_history['epoch'], dt_gap, 
             color=dt_color, linewidth=2, marker='o', markersize=4, label='Dual-Tower')
    ax4.plot(tm_history['epoch'], tm_gap, 
             color=tm_color, linewidth=2, marker='s', markersize=4, label='TimeMixer')
    ax4.axhline(y=0, color='green', linestyle='--', linewidth=2, label='No Gap')
    
    ax4.set_xlabel('Epoch', fontsize=11)
    ax4.set_ylabel('Val Loss - Train Loss', fontsize=11)
    ax4.set_title('Generalization Gap', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    # 5. 学习率对比
    ax5 = axes[1, 1]
    ax5.plot(dt_history['epoch'], dt_history['lr'], 
             color=dt_color, linewidth=2, marker='o', markersize=4, label='Dual-Tower')
    ax5.plot(tm_history['epoch'], tm_history['lr'], 
             color=tm_color, linewidth=2, marker='s', markersize=4, label='TimeMixer')
    ax5.set_xlabel('Epoch', fontsize=11)
    ax5.set_ylabel('Learning Rate', fontsize=11)
    ax5.set_title('Learning Rate Schedule', fontsize=13, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(True, alpha=0.3)
    ax5.set_yscale('log')
    
    # 6. 性能指标汇总表
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # 创建汇总表格
    dt_params = dt_summary.get('total_params', dt_summary.get('parameters', 'N/A'))
    tm_params = tm_summary.get('total_params', tm_summary.get('parameters', 'N/A'))
    # 确保参数是整数
    try:
        dt_params_int = int(dt_params)
        tm_params_int = int(tm_params)
    except (ValueError, TypeError):
        dt_params_int = 0
        tm_params_int = 0

    table_data = [
        ['Metric', 'Dual-Tower', 'TimeMixer', 'Winner'],
        ['Parameters', f'{dt_params_int:,}', f'{tm_params_int:,}', '-'],
        ['Best Val Loss', f'{dt_best_val:.4f}', f'{tm_best_val:.4f}', 
         'Dual-Tower' if dt_best_val < tm_best_val else 'TimeMixer'],
        ['Best Epoch', f'{dt_best_epoch}', f'{tm_best_epoch}', '-'],
        ['Final Train Loss', f"{dt_history['train_loss'].iloc[-1]:.4f}", 
         f"{tm_history['train_loss'].iloc[-1]:.4f}", '-'],
        ['Final Val Loss', f"{dt_history['val_loss'].iloc[-1]:.4f}", 
         f"{tm_history['val_loss'].iloc[-1]:.4f}", '-'],
        ['Total Epochs', f'{len(dt_history)}', f'{len(tm_history)}', '-'],
        ['Overfitting Ratio', f'{dt_ratios.iloc[-1]:.2f}', f'{tm_ratios.iloc[-1]:.2f}', 
         'TimeMixer' if tm_ratios.iloc[-1] < dt_ratios.iloc[-1] else 'Dual-Tower'],
    ]
    
    table = ax6.table(cellText=table_data, loc='center', cellLoc='center',
                     colWidths=[0.28, 0.24, 0.24, 0.18])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    
    # 设置表头样式
    for i in range(4):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(color='white', fontweight='bold')
    
    # 设置交替行颜色
    for i in range(1, len(table_data)):
        for j in range(4):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#D6DCE4')
            else:
                table[(i, j)].set_facecolor('#FFFFFF')
    
    ax6.set_title('Performance Summary', fontsize=13, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    # 保存对比图
    comparison_path = output_dir / 'model_comparison.png'
    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
    print(f"✅ 对比图已保存: {comparison_path}")
    
    return comparison_path

def generate_report(tm_history, dt_history, tm_summary, dt_summary, output_dir):
    """生成文字报告"""
    
    output_dir = Path(output_dir)
    
    dt_best_epoch = dt_history.loc[dt_history['val_loss'].idxmin(), 'epoch']
    dt_best_val = dt_history['val_loss'].min()
    dt_final_val = dt_history['val_loss'].iloc[-1]
    dt_ratios = dt_history['val_loss'] / dt_history['train_loss']
    dt_params = dt_summary.get('total_params', dt_summary.get('parameters', 'N/A'))
    dt_params_int = int(dt_params) if str(dt_params).isdigit() else 0
    
    tm_best_epoch = tm_history.loc[tm_history['val_loss'].idxmin(), 'epoch']
    tm_best_val = tm_history['val_loss'].min()
    tm_final_val = tm_history['val_loss'].iloc[-1]
    tm_ratios = tm_history['val_loss'] / tm_history['train_loss']
    tm_params = tm_summary.get('total_params', tm_summary.get('parameters', 'N/A'))
    tm_params_int = int(tm_params) if str(tm_params).isdigit() else 0
    
    report = f"""
================================================================================
                    Dual-Tower vs TimeMixer 模型对比报告
================================================================================

📅 生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                              1. 数据集信息
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  训练集: 269,423 样本
  验证集:  29,922 样本
  测试集:  31,255 样本
  任务:    Light Sensor (LS) 传感器预测
  输入:    72小时历史数据 (864步)
  输出:    24小时预测数据 (288步)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                              2. 模型架构对比
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ┌─────────────────┬──────────────────────┬──────────────────────┐
  │     属性        │     Dual-Tower       │      TimeMixer       │
  ├─────────────────┼──────────────────────┼──────────────────────┤
  │ 参数量          │  {dt_params_int:>18,} │  {tm_params_int:>18,} │
  │ 架构类型        │  Dual-Tower          │  TimeMixer           │
  │                 │  (Context + Query)    │  (PastDecomposable)  │
  ├─────────────────┼──────────────────────┼──────────────────────┤
  │ 核心组件        │  TimeMixer PDM       │  TimeMixer PDM       │
  │                 │  + RFF + MLP         │  + MultiScale Mixing │
  └─────────────────┴──────────────────────┴──────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                              3. 训练配置对比
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ┌─────────────────┬──────────────────────┬──────────────────────┐
  │     配置        │     Dual-Tower       │      TimeMixer       │
  ├─────────────────┼──────────────────────┼──────────────────────┤
  │ 学习率          │  8e-6               │  8e-6               │
  │ Batch Size      │  64                  │  64                  │
  │ Weight Decay    │  0.01                │  0.01                │
  │ Dropout         │  0.15                │  0.15                │
  │ Early Stop      │  ✓ (patience=5)      │  ✓ (patience=5)      │
  └─────────────────┴──────────────────────┴──────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                              4. 训练结果对比
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  ┌────────────────────────┬──────────────────────┬──────────────────────┐
  │        指标            │     Dual-Tower       │      TimeMixer       │
  ├────────────────────────┼──────────────────────┼──────────────────────┤
  │ 最佳验证损失          │  {dt_best_val:>18.4f} │  {tm_best_val:>18.4f} │
  │ 最佳 Epoch            │  {dt_best_epoch:>18d} │  {tm_best_epoch:>18d} │
  │ 最终训练损失          │  {dt_history['train_loss'].iloc[-1]:>18.4f} │  {tm_history['train_loss'].iloc[-1]:>18.4f} │
  │ 最终验证损失          │  {dt_final_val:>18.4f} │  {tm_final_val:>18.4f} │
  │ 过拟合比率 (Val/Train)│  {dt_ratios.iloc[-1]:>18.2f} │  {tm_ratios.iloc[-1]:>18.2f} │
  │ 总训练轮数            │  {len(dt_history):>18d} │  {len(tm_history):>18d} │
  │ 总训练时间 (小时)     │  {dt_history['total_time_sec'].iloc[-1]/3600:>18.2f} │  {tm_history['total_time_sec'].iloc[-1]/3600:>18.2f} │
  └────────────────────────┴──────────────────────┴──────────────────────┘

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                              5. 分析结论
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"""
    
    # 确定获胜者
    val_winner = "Dual-Tower" if dt_best_val < tm_best_val else "TimeMixer"
    ratio_winner = "TimeMixer" if tm_ratios.iloc[-1] < dt_ratios.iloc[-1] else "Dual-Tower"
    
    report += f"""
  ✓ 验证损失表现: {val_winner} 更优 (差异: {abs(dt_best_val - tm_best_val):.4f})
  ✓ 抗过拟合能力: {ratio_winner} 更优 (比率: {'%.2f' % min(dt_ratios.iloc[-1], tm_ratios.iloc[-1])})
  ✓ 参数效率:    {'相同' if dt_summary.get('parameters') == tm_summary.get('parameters') else '需分析'}
  
  📌 综合评价:
"""
    
    if dt_best_val < tm_best_val:
        report += f"""
  • Dual-Tower 在验证损失上表现更好，可能更适合当前任务
  • Dual-Tower 的 Context + Query 架构可能更好地捕捉了传感器的时间模式
"""
    else:
        report += f"""
  • TimeMixer 在验证损失上表现更好，展示了其多尺度混合的有效性
  • TimeMixer 的 PastDecomposableMixing 机制可能更好地分解了时间序列
"""
    
    if tm_ratios.iloc[-1] < dt_ratios.iloc[-1]:
        report += f"""
  • TimeMixer 的过拟合比率更低，说明其正则化效果更好
  • TimeMixer 可能需要更少的正则化手段
"""
    else:
        report += f"""
  • Dual-Tower 的过拟合比率更低，说明其正则化效果更好
  • Dual-Tower 可能更适合数据较少的场景
"""

    report += f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                              6. 建议
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  1. 如需进一步优化，建议使用最佳模型的 checkpoint 进行预测验证
  2. 可以尝试调整学习率或增加训练数据来改善过拟合
  3. 对于生产环境，建议选择验证损失更低的模型

================================================================================
                              报告生成完成
================================================================================
"""
    
    # 保存报告
    report_path = output_dir / 'comparison_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✅ 对比报告已保存: {report_path}")
    print(report)
    
    return report_path

def main():
    args = parse_args()
    
    print("=" * 60)
    print("🔍 Dual-Tower vs TimeMixer 模型对比分析")
    print("=" * 60)
    
    # 创建输出目录
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    print(f"\n📂 加载 Dual-Tower 结果: {args.dual_tower}")
    dt_history = load_history(args.dual_tower)
    dt_summary = load_summary(args.dual_tower)
    
    print(f"📂 加载 TimeMixer 结果: {args.timemixer}")
    tm_history = load_history(args.timemixer)
    tm_summary = load_summary(args.timemixer)
    
    print(f"\n📊 数据加载完成:")
    print(f"   Dual-Tower: {len(dt_history)} epochs")
    print(f"   TimeMixer:   {len(tm_history)} epochs")
    
    # 生成对比图
    print(f"\n🎨 生成对比图...")
    plot_comparison(tm_history, dt_history, tm_summary, dt_summary, output_dir)
    
    # 生成报告
    print(f"\n📝 生成对比报告...")
    generate_report(tm_history, dt_history, tm_summary, dt_summary, output_dir)
    
    print(f"\n✅ 对比分析完成! 结果保存在: {output_dir}")

if __name__ == '__main__':
    main()
