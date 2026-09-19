"""
增强版 Dual-Tower 训练曲线对比分析
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 读取数据
dt_history = pd.read_csv('/root/Smart-Home-Assistant-pushu/Two-tower/src/18ls_enhanced/training_history.csv')

# 检查 TimeMixer 训练历史
try:
    tm_history = pd.read_csv('/root/Smart-Home-Assistant-pushu/Two-tower/src/timemixer_18ls/training_history.csv')
    tm_exists = True
except:
    tm_exists = False
    print("TimeMixer 训练历史不存在")

# 创建图表
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 图1: Dual-Tower 训练/验证损失
ax1 = axes[0, 0]
ax1.plot(dt_history['epoch'], dt_history['train_loss'], 'b-', label='Train Loss', linewidth=2)
ax1.plot(dt_history['epoch'], dt_history['val_loss'], 'r-', label='Val Loss', linewidth=2)
ax1.axvline(x=7, color='green', linestyle='--', alpha=0.7, label=f'Best Epoch (7)')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (MSE)')
ax1.set_title('Dual-Tower Enhanced - Training Curves', fontsize=12)
ax1.legend()
ax1.grid(True, alpha=0.3)

# 图2: 过拟合分析
ax2 = axes[0, 1]
dt_history['overfit_ratio'] = dt_history['val_loss'] / dt_history['train_loss']
ax2.plot(dt_history['epoch'], dt_history['overfit_ratio'], 'purple', linewidth=2)
ax2.axhline(y=1.0, color='red', linestyle='--', alpha=0.7, label='No Overfit')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Val/Train Ratio')
ax2.set_title('Overfitting Analysis', fontsize=12)
ax2.legend()
ax2.grid(True, alpha=0.3)

# 图3: 学习率变化
ax3 = axes[1, 0]
ax3.plot(dt_history['epoch'], dt_history['lr'], 'orange', linewidth=2, marker='o')
ax3.set_xlabel('Epoch')
ax3.set_ylabel('Learning Rate')
ax3.set_title('Learning Rate Schedule', fontsize=12)
ax3.set_yscale('log')
ax3.grid(True, alpha=0.3)

# 图4: 对比表格
ax4 = axes[1, 1]
ax4.axis('off')

if tm_exists:
    # 对比数据
    comparison_data = [
        ['Metric', 'Dual-Tower Enhanced', 'TimeMixer'],
        ['Parameters', '1,468,317', '4,960,674'],
        ['Best Val Loss', f'{dt_history["val_loss"].min():.4f}', f'{tm_history["val_loss"].min():.4f}'],
        ['Best Epoch', f'{dt_history.loc[dt_history["val_loss"].idxmin(), "epoch"]}', 
         f'{tm_history.loc[tm_history["val_loss"].idxmin(), "epoch"]}'],
        ['Train Loss (Final)', f'{dt_history["train_loss"].iloc[-1]:.4f}', 
         f'{tm_history["train_loss"].iloc[-1]:.4f}'],
        ['Val Loss (Final)', f'{dt_history["val_loss"].iloc[-1]:.4f}', 
         f'{tm_history["val_loss"].iloc[-1]:.4f}'],
        ['Overfit Ratio (Final)', f'{dt_history["overfit_ratio"].iloc[-1]:.2f}',
         f'{tm_history["val_loss"].iloc[-1]/tm_history["train_loss"].iloc[-1]:.2f}'],
        ['Epochs Trained', f'{len(dt_history)}', f'{len(tm_history)}'],
    ]
    
    table = ax4.table(cellText=comparison_data, loc='center', cellLoc='center',
                       colWidths=[0.35, 0.35, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)
    ax4.set_title('Model Comparison Summary', fontsize=12, pad=20)
else:
    ax4.text(0.5, 0.5, 'TimeMixer data\nnot available', ha='center', va='center', fontsize=14)

plt.tight_layout()
plt.savefig('/root/Smart-Home-Assistant-pushu/Two-tower/src/18ls_enhanced/training_curves.png', dpi=150, bbox_inches='tight')
plt.close()

print("训练曲线已保存到: /root/Smart-Home-Assistant-pushu/Two-tower/src/18ls_enhanced/training_curves.png")

# 打印分析结果
print("\n" + "="*60)
print("📊 增强版 Dual-Tower 训练分析")
print("="*60)
print(f"最佳验证损失: {dt_history['val_loss'].min():.4f} (Epoch {dt_history.loc[dt_history['val_loss'].idxmin(), 'epoch']})")
print(f"最终训练损失: {dt_history['train_loss'].iloc[-1]:.4f}")
print(f"最终验证损失: {dt_history['val_loss'].iloc[-1]:.4f}")
print(f"过拟合比率: {dt_history['overfit_ratio'].iloc[-1]:.2f}")
print(f"训练 Epochs: {len(dt_history)}")
print("="*60)

if tm_exists:
    print("\n📈 TimeMixer 对比")
    print(f"最佳验证损失: {tm_history['val_loss'].min():.4f}")
    print("="*60)
