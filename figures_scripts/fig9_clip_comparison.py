import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from pathlib import Path

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
Path("figures").mkdir(exist_ok=True)

# CLIP 各方法结果
methods = [
    "Zero-shot\n(Generic)",
    "Zero-shot\n(Morphology)",
    "Zero-shot\n(Medical)",
    "kNN\n(k=5)",
    "Prototype\nClassifier",
    "Linear\nProbe",
    "Prompt\nTuning",
]
f1s = [0.0811, 0.0836, 0.1006, 0.3315, 0.3438, 0.4314, 0.4460]
colors = ['#F4B183','#F4B183','#F4B183',
          '#9DC3E6','#9DC3E6',
          '#2E75B6','#2E75B6']

fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(methods, f1s, color=colors, edgecolor='white', width=0.6)

# 参考线：UNI+LoRA v8
ax.axhline(y=0.6934, color='red', linestyle='--', linewidth=2,
            label='UNI + LoRA v8 (0.6934)')
ax.axhline(y=0.5406, color='orange', linestyle='--', linewidth=1.5,
            label='UNI + LogReg (0.5406)')

ax.set_ylim(0, 0.80)
ax.set_ylabel("CV macro-F1", fontsize=12)
ax.set_title("CLIP Methods Comparison (All Few-shot Directions)", fontsize=13)
ax.legend(fontsize=10, loc='upper left')
ax.grid(True, axis='y', alpha=0.3)

for bar, f1 in zip(bars, f1s):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.008,
            f"{f1:.4f}", ha='center', va='bottom', fontsize=9)

# 分组标注
ax.text(1.0, 0.12, 'Zero-shot', ha='center', fontsize=9,
         color='#C55A11', style='italic')
ax.text(3.5, 0.38, 'Few-shot', ha='center', fontsize=9,
         color='#1F4E79', style='italic')

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#F4B183', label='Zero-shot'),
    Patch(facecolor='#9DC3E6', label='Few-shot (no training)'),
    Patch(facecolor='#2E75B6', label='Few-shot (with training)'),
]
ax.legend(handles=legend_elements +
          [plt.Line2D([0],[0], color='red', linestyle='--', linewidth=2,
                       label='UNI+LoRA v8 (0.6934)'),
           plt.Line2D([0],[0], color='orange', linestyle='--', linewidth=1.5,
                       label='UNI+LogReg (0.5406)')],
          fontsize=9, loc='upper left')

plt.tight_layout()
plt.savefig("figures/fig9_clip_comparison.png", dpi=150)
plt.close()
print("✓ 已保存 figures/fig9_clip_comparison.png")