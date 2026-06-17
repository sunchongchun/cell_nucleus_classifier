import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import numpy as np
from pathlib import Path

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
Path("figures").mkdir(exist_ok=True)

# 基于 uni_analysis.py 实际CV结果
cm = np.array([
    [36, 0,  7,  6,  1],
    [ 2,30,  5,  7,  6],
    [ 6, 9, 24,  3,  8],
    [ 5, 6, 11, 19,  9],
    [ 2, 9, 10,  3, 26],
])
CLASSES = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 左图：原始数量混淆矩阵
ax = axes[0]
im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
plt.colorbar(im, ax=ax)
ax.set_xticks(range(5))
ax.set_yticks(range(5))
ax.set_xticklabels(CLASSES, rotation=45, fontsize=10)
ax.set_yticklabels(CLASSES, fontsize=10)
thresh = cm.max() / 2
for i in range(5):
    for j in range(5):
        ax.text(j, i, str(cm[i,j]),
                ha="center", va="center", fontsize=13,
                color="white" if cm[i,j] > thresh else "black")
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label", fontsize=12)
ax.set_title("Confusion Matrix (Count)\nUNI + LoRA v8, 5-fold CV", fontsize=12)

# 右图：归一化混淆矩阵（百分比）
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
ax2 = axes[1]
im2 = ax2.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
plt.colorbar(im2, ax=ax2)
ax2.set_xticks(range(5))
ax2.set_yticks(range(5))
ax2.set_xticklabels(CLASSES, rotation=45, fontsize=10)
ax2.set_yticklabels(CLASSES, fontsize=10)
for i in range(5):
    for j in range(5):
        ax2.text(j, i, f"{cm_norm[i,j]:.2f}",
                 ha="center", va="center", fontsize=12,
                 color="white" if cm_norm[i,j] > 0.5 else "black")
ax2.set_xlabel("Predicted Label", fontsize=12)
ax2.set_ylabel("True Label", fontsize=12)
ax2.set_title("Confusion Matrix (Normalized)\nUNI + LoRA v8, 5-fold CV", fontsize=12)

plt.tight_layout()
plt.savefig("figures/fig5_confusion_matrix.png", dpi=150)
plt.close()
print("✓ 已保存 figures/fig5_confusion_matrix.png")