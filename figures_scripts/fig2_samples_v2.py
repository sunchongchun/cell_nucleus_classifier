import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from PIL import Image
import numpy as np

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
N_SHOW    = 8
Path("figures").mkdir(exist_ok=True)

fig, axes = plt.subplots(len(CLASSES), N_SHOW, figsize=(20, 14))
fig.patch.set_facecolor('white')

for row, cls in enumerate(CLASSES):
    paths = sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
            sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg"))
    paths = paths[:N_SHOW]
    for col, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        axes[row, col].imshow(np.array(img))
        axes[row, col].axis("off")
        # 第一列加类别标签
        if col == 0:
            axes[row, col].text(-0.15, 0.5, cls,
                                 transform=axes[row, col].transAxes,
                                 fontsize=13, fontweight='bold',
                                 va='center', ha='right',
                                 color='black')

plt.suptitle("Training Set Samples (8 images per class)",
              fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig("figures/fig2_samples.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 已保存 figures/fig2_samples.png")