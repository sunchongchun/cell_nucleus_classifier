import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
Path("figures").mkdir(exist_ok=True)

# 基于 diagnose.py 实际记录的数据
epochs   = [5,10,15,20,25,30,35,40,45,50,55,60,65,70]
train_f1 = [0.2226,0.3429,0.5352,0.6706,0.7517,0.8445,
            0.8544,0.9353,0.9900,0.9900,0.9950,0.9900,0.9950,0.9950]
val_f1   = [0.0746,0.1600,0.3347,0.5240,0.3362,0.5469,
            0.4792,0.5987,0.6093,0.6595,0.6442,0.6430,0.6078,0.6065]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左图：完整训练曲线
ax = axes[0]
ax.plot(epochs, train_f1, 'b-o', markersize=5, linewidth=2, label='Train macro-F1')
ax.plot(epochs, val_f1,   'r-o', markersize=5, linewidth=2, label='Val macro-F1')
ax.fill_between(epochs, val_f1, train_f1, alpha=0.15, color='orange', label='Overfitting Gap')
ax.axvline(x=50, color='green', linestyle='--', linewidth=1.5, label='Val Peak (Epoch 50)')
ax.axhline(y=0.6595, color='green', linestyle=':', linewidth=1, alpha=0.7)
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("macro-F1", fontsize=12)
ax.set_title("Training Curve (UNI + LoRA v8, Fold 1)", fontsize=13)
ax.legend(fontsize=10)
ax.set_ylim(0, 1.05)
ax.grid(True, alpha=0.3)
ax.annotate(f'Best Val F1=0.6595',
             xy=(50, 0.6595), xytext=(55, 0.55),
             arrowprops=dict(arrowstyle='->', color='green'),
             fontsize=10, color='green')

# 右图：Gap 变化曲线
ax2 = axes[1]
gaps = [t - v for t, v in zip(train_f1, val_f1)]
ax2.plot(epochs, gaps, 'purple', marker='s', markersize=5, linewidth=2)
ax2.axhline(y=0.20, color='orange', linestyle='--', linewidth=1.5, label='Gap=0.20 (mild overfit)')
ax2.axhline(y=0.30, color='red',    linestyle='--', linewidth=1.5, label='Gap=0.30 (severe overfit)')
ax2.fill_between(epochs, gaps, 0, alpha=0.2, color='purple')
ax2.set_xlabel("Epoch", fontsize=12)
ax2.set_ylabel("Train F1 - Val F1", fontsize=12)
ax2.set_title("Overfitting Gap Over Training", fontsize=13)
ax2.legend(fontsize=10)
ax2.set_ylim(0, 0.5)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/fig4_training_curve.png", dpi=150)
plt.close()
print("✓ 已保存 figures/fig4_training_curve.png")