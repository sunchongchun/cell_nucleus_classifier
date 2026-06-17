import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from pathlib import Path

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
Path("figures").mkdir(exist_ok=True)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# ── 子图1：LoRA 秩 r 的影响 ────────────────────────────────
ax = axes[0]
r_labels = ['r=8', 'r=16\n(Optimal)', 'r=32']
f1_by_r  = [0.6458, 0.6695, 0.6610]
x = np.arange(len(r_labels))
colors1 = ['#9DC3E6', '#1F4E79', '#9DC3E6']
bars = ax.bar(x, f1_by_r, color=colors1, width=0.5, edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(r_labels, fontsize=11)
ax.set_xlabel("LoRA Rank (r)", fontsize=12)
ax.set_ylabel("CV macro-F1", fontsize=12)
ax.set_title("Effect of LoRA Rank", fontsize=13)
ax.set_ylim(0.62, 0.69)
ax.grid(True, axis='y', alpha=0.3)
for bar, f1 in zip(bars, f1_by_r):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.001,
            f"{f1:.4f}", ha='center', va='bottom', fontsize=10)

# ── 子图2：Warmup 轮数的影响 ───────────────────────────────
ax2 = axes[1]
warmup_labels = ['No\nWarmup', 'Warmup=5\n(Optimal)', 'Warmup=10']
f1_warmup     = [0.6695, 0.6934, 0.6795]
x2 = np.arange(len(warmup_labels))
colors2 = ['#9DC3E6', '#1F4E79', '#9DC3E6']
bars2 = ax2.bar(x2, f1_warmup, color=colors2, width=0.5, edgecolor='white')
ax2.set_xticks(x2)
ax2.set_xticklabels(warmup_labels, fontsize=10)
ax2.set_xlabel("Warmup Epochs", fontsize=12)
ax2.set_ylabel("CV macro-F1", fontsize=12)
ax2.set_title("Effect of Warmup", fontsize=13)
ax2.set_ylim(0.65, 0.71)
ax2.grid(True, axis='y', alpha=0.3)
for bar, f1 in zip(bars2, f1_warmup):
    ax2.text(bar.get_x() + bar.get_width()/2,
              bar.get_height() + 0.0005,
              f"{f1:.4f}", ha='center', va='bottom', fontsize=10)

# ── 子图3：损失函数的影响 ──────────────────────────────────
ax3 = axes[2]
loss_labels = ['CrossEntropy\n(No Weight)', 'CrossEntropy\n+Weight\n(Optimal)', 'Focal Loss\n(gamma=2)']
f1_loss     = [0.6695, 0.6934, 0.6505]
x3 = np.arange(len(loss_labels))
colors3 = ['#9DC3E6', '#1F4E79', '#9DC3E6']
bars3 = ax3.bar(x3, f1_loss, color=colors3, width=0.5, edgecolor='white')
ax3.set_xticks(x3)
ax3.set_xticklabels(loss_labels, fontsize=10)
ax3.set_xlabel("Loss Function", fontsize=12)
ax3.set_ylabel("CV macro-F1", fontsize=12)
ax3.set_title("Effect of Loss Function", fontsize=13)
ax3.set_ylim(0.62, 0.71)
ax3.grid(True, axis='y', alpha=0.3)
for bar, f1 in zip(bars3, f1_loss):
    ax3.text(bar.get_x() + bar.get_width()/2,
              bar.get_height() + 0.0005,
              f"{f1:.4f}", ha='center', va='bottom', fontsize=10)

plt.suptitle("Ablation Study: Key Hyperparameter Effects", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("figures/fig10_ablation.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 已保存 figures/fig10_ablation.png")