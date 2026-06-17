import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from pathlib import Path

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
Path("figures").mkdir(exist_ok=True)

# 所有实验结果
methods = [
    "DINOv2\n+LogReg",
    "CLIP\n+LogReg",
    "UNI\n+LogReg",
    "LoRA v1\n(r=8,30ep)",
    "LoRA v2\n(r=8,80ep)",
    "LoRA v3\n(r=16)",
    "LoRA v6\n(Mixup)",
    "LoRA v7\n(Warmup10)",
    "LoRA v8\n(Final)",
]
f1s = [0.5229, 0.4314, 0.5406, 0.5152, 0.6458, 0.6695, 0.6379, 0.6795, 0.6934]
bas = [None,   None,   0.5400, 0.5200, 0.6440, 0.6680, 0.6400, 0.6800, 0.6960]

colors = ['#BDD7EE','#BDD7EE',
          '#9DC3E6',
          '#70AD47','#70AD47',
          '#2E75B6','#2E75B6','#2E75B6',
          '#1F4E79']

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(methods))
bars = ax.bar(x, f1s, color=colors, edgecolor='white',
               width=0.6, zorder=3)

# balanced accuracy 点
for i, ba in enumerate(bas):
    if ba is not None:
        ax.plot(i, ba, 'r^', markersize=8, zorder=4)

ax.set_xticks(x)
ax.set_xticklabels(methods, fontsize=9.5)
ax.set_ylim(0.35, 0.75)
ax.set_ylabel("CV macro-F1", fontsize=13)
ax.set_title("Comparison of All Methods (CV macro-F1)", fontsize=14)
ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
ax.grid(True, axis='y', alpha=0.3, zorder=0)

for bar, f1 in zip(bars, f1s):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.003,
            f"{f1:.4f}", ha='center', va='bottom', fontsize=9)

# 图例
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
legend_elements = [
    Patch(facecolor='#BDD7EE', label='CLIP/DINOv2 Linear Probe'),
    Patch(facecolor='#9DC3E6', label='UNI Linear Probe'),
    Patch(facecolor='#70AD47', label='LoRA (r=8)'),
    Patch(facecolor='#2E75B6', label='LoRA (r=16)'),
    Patch(facecolor='#1F4E79', label='LoRA v8 (Final)'),
    Line2D([0],[0], marker='^', color='r', markersize=8,
           label='Balanced Accuracy', linestyle='None'),
]
ax.legend(handles=legend_elements, fontsize=9, loc='upper left')

plt.tight_layout()
plt.savefig("figures/fig6_comparison.png", dpi=150)
plt.close()
print("✓ 已保存 figures/fig6_comparison.png")