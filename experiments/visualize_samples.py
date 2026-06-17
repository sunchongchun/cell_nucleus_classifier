import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 不弹窗，直接保存图片
from pathlib import Path
from PIL import Image
import numpy as np

TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
N_SHOW    = 8  # 每类显示8张

fig, axes = plt.subplots(len(CLASSES), N_SHOW, figsize=(20, 12))

for row, cls in enumerate(CLASSES):
    paths = sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
            sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg"))
    paths = paths[:N_SHOW]
    for col, p in enumerate(paths):
        img = Image.open(p).convert("RGB")
        axes[row, col].imshow(np.array(img))
        axes[row, col].axis("off")
        if col == 0:
            axes[row, col].set_title(cls, fontsize=12, loc="left")

plt.tight_layout()
plt.savefig("samples.png", dpi=150, bbox_inches="tight")
print("已保存到 samples.png")