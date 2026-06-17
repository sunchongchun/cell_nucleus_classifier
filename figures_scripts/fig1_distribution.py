import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from collections import Counter

matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False

TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
Path("figures").mkdir(exist_ok=True)

def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(cls)
    return paths, labels

paths, labels = load_train_data()
counts = Counter(labels)

fig, ax = plt.subplots(figsize=(8, 5))
colors = ['#2E75B6','#ED7D31','#A9D18E','#FF0000','#7030A0']
bars = ax.bar(CLASSES, [counts[c] for c in CLASSES], color=colors)

ax.set_xlabel("类别", fontsize=13)
ax.set_ylabel("样本数量", fontsize=13)
ax.set_title("训练集各类别样本数量分布", fontsize=15)
for bar, cls in zip(bars, CLASSES):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3,
            str(counts[cls]),
            ha='center', va='bottom', fontsize=12)
ax.set_ylim(0, 60)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig("figures/fig1_class_distribution.png", dpi=150)
plt.close()
print("✓ 已保存 figures/fig1_class_distribution.png")