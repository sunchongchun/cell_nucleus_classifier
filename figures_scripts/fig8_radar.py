import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from pathlib import Path

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
Path("figures").mkdir(exist_ok=True)

CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
precision = [0.79, 0.78, 0.61, 0.71, 0.61]
recall    = [0.74, 0.78, 0.56, 0.68, 0.72]
f1        = [0.76, 0.78, 0.58, 0.69, 0.66]
x     = np.arange(len(CLASSES))
width = 0.25

# ── 图A：分组柱状图 ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
bars1 = ax.bar(x - width, precision, width, label='Precision',
                color='#2E75B6', alpha=0.85)
bars2 = ax.bar(x,          recall,    width, label='Recall',
                color='#ED7D31', alpha=0.85)
bars3 = ax.bar(x + width,  f1,        width, label='F1-score',
                color='#70AD47', alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(CLASSES, fontsize=12)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score", fontsize=12)
ax.set_title("Per-class Metrics (UNI + LoRA v8)", fontsize=13)
ax.legend(fontsize=11)
ax.grid(True, axis='y', alpha=0.3)
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f"{bar.get_height():.2f}",
                ha='center', va='bottom', fontsize=9)
plt.tight_layout()
plt.savefig("figures/fig8a_per_class_bar.png", dpi=150)
plt.close()
print("✓ 已保存 figures/fig8a_per_class_bar.png")

# ── 图B：雷达图 ────────────────────────────────────────────
angles = np.linspace(0, 2*np.pi, len(CLASSES), endpoint=False).tolist()
angles += angles[:1]

fig = plt.figure(figsize=(7, 7))
ax2 = fig.add_subplot(111, polar=True)

colors_radar = ['#2E75B6', '#ED7D31', '#70AD47']
labels_radar = ['Precision', 'Recall', 'F1-score']
data_radar   = [precision, recall, f1]

for data, color, label in zip(data_radar, colors_radar, labels_radar):
    vals = data + data[:1]
    ax2.plot(angles, vals, 'o-', linewidth=2, color=color, label=label)
    ax2.fill(angles, vals, alpha=0.12, color=color)

ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(CLASSES, fontsize=13, fontweight='bold')
ax2.set_ylim(0, 1.0)
ax2.set_yticks([0.2, 0.4, 0.6, 0.8])
ax2.set_yticklabels(['0.2','0.4','0.6','0.8'], fontsize=9, color='gray')
ax2.set_title("Per-class Radar Chart (UNI + LoRA v8)",
               fontsize=13, pad=20)
ax2.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1), fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/fig8b_per_class_radar.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 已保存 figures/fig8b_per_class_radar.png")