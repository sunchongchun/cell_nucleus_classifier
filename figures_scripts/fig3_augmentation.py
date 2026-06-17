import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False

TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
Path("figures").mkdir(exist_ok=True)

aug_tf = A.Compose([
    A.Resize(224, 224),
    A.RandomRotate90(p=1.0),
    A.HorizontalFlip(p=1.0),
    A.HueSaturationValue(hue_shift_limit=10,
                          sat_shift_limit=20,
                          val_shift_limit=15, p=1.0),
    A.RandomBrightnessContrast(brightness_limit=0.2,
                                contrast_limit=0.3, p=1.0),
    A.ElasticTransform(alpha=30, sigma=5, p=1.0),
    A.GaussianBlur(blur_limit=(3,5), p=1.0),
])

clean_tf = A.Resize(224, 224)

# 每类取第1张
sample_paths = []
for cls in CLASSES:
    paths = sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png"))
    sample_paths.append(str(paths[0]))

fig, axes = plt.subplots(3, 5, figsize=(18, 11))

for col, (cls, p) in enumerate(zip(CLASSES, sample_paths)):
    img_np = np.array(Image.open(p).convert("RGB"))

    # 第1行：原图
    orig = clean_tf(image=img_np)["image"]
    axes[0, col].imshow(orig)
    axes[0, col].set_title(cls, fontsize=11)
    axes[0, col].axis("off")

    # 第2行：增强版本1
    np.random.seed(42)
    aug1 = aug_tf(image=img_np)["image"]
    axes[1, col].imshow(aug1)
    axes[1, col].axis("off")

    # 第3行：增强版本2
    np.random.seed(123)
    aug2 = aug_tf(image=img_np)["image"]
    axes[2, col].imshow(aug2)
    axes[2, col].axis("off")

axes[0, 0].set_ylabel("原图", fontsize=12, rotation=0, labelpad=40, va='center')
axes[1, 0].set_ylabel("增强版本1", fontsize=12, rotation=0, labelpad=55, va='center')
axes[2, 0].set_ylabel("增强版本2", fontsize=12, rotation=0, labelpad=55, va='center')

plt.suptitle("数据增强效果展示（原图 vs 两种增强结果）", fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig("figures/fig3_augmentation.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 已保存 figures/fig3_augmentation.png")