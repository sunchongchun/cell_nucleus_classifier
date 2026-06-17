import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torchvision.transforms as T
import warnings
warnings.filterwarnings("ignore")

TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED      = 42
AUG_TIMES = 30
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(cls)
    print(f"训练集: {len(paths)} 张")
    return paths, labels

clean_tf = T.Compose([
    T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])

medical_aug = A.Compose([
    A.Resize(224, 224),
    A.RandomRotate90(p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=45, p=0.8),
    A.HueSaturationValue(
        hue_shift_limit=10,
        sat_shift_limit=20,
        val_shift_limit=15,
        p=0.7
    ),
    A.RandomBrightnessContrast(
        brightness_limit=0.2,
        contrast_limit=0.3,
        p=0.7
    ),
    A.ElasticTransform(alpha=30, sigma=5, p=0.4),
    A.GaussianBlur(blur_limit=(3, 5), p=0.3),
    A.GaussNoise(var_limit=(5, 25), p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

@torch.no_grad()
def extract_clean(model, paths):
    feats = []
    for p in tqdm(paths, desc="干净特征"):
        img = Image.open(p).convert("RGB")
        x   = clean_tf(img).unsqueeze(0).to(DEVICE)
        f   = F.normalize(model(x), dim=-1)
        feats.append(f.squeeze(0).cpu().numpy())
    return np.array(feats)

@torch.no_grad()
def extract_aug(model, paths, aug_times):
    """
    对每张图生成 aug_times 个增强版本
    返回顺序：图0的aug0, 图0的aug1, ... 图0的aug29, 图1的aug0 ...
    标签同理扩充
    """
    feats = []
    for p in tqdm(paths, desc=f"增强特征 ×{aug_times}"):
        img_np = np.array(Image.open(p).convert("RGB"))
        for i in range(aug_times):
            if i == 0:
                # 第一个用干净变换
                img_pil = Image.fromarray(img_np)
                x = clean_tf(img_pil).unsqueeze(0).to(DEVICE)
            else:
                aug = medical_aug(image=img_np)["image"]
                x   = aug.unsqueeze(0).to(DEVICE)
            f = F.normalize(model(x), dim=-1)
            feats.append(f.squeeze(0).cpu().numpy())
    return np.array(feats)  # (250*aug_times, 384)

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    print("加载 DINOv2 ViT-S/14 ...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
    model = model.to(DEVICE).eval()

    # 提取干净特征（250张）
    print("\n提取干净特征 ...")
    feats_clean = extract_clean(model, paths)

    # 提取增强特征（250×30=7500张）
    print(f"\n提取增强特征 ×{AUG_TIMES} ...")
    feats_aug = extract_aug(model, paths, AUG_TIMES)
    # 标签对齐：每张图重复 aug_times 次
    labels_aug = np.repeat(labels_int, AUG_TIMES)
    print(f"增强训练集: {feats_aug.shape}, 标签: {labels_aug.shape}")

    # CV：每折的验证集用干净特征，训练集用增强特征
    print("\n5折CV（验证用干净特征，训练用增强特征）...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(feats_clean, labels_int)):
        # 训练：取 tr_idx 对应的所有增强版本
        # feats_aug 排列是 [图0×30, 图1×30, ...]
        # 图i 对应 feats_aug[i*AUG_TIMES : (i+1)*AUG_TIMES]
        tr_feats  = np.concatenate([feats_aug[i*AUG_TIMES:(i+1)*AUG_TIMES] for i in tr_idx])
        tr_labels = np.concatenate([np.full(AUG_TIMES, labels_int[i]) for i in tr_idx])

        # 验证：干净特征
        val_feats  = feats_clean[val_idx]
        val_labels = labels_int[val_idx]

        clf = LogisticRegression(
            C=10.0, max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="multinomial",
            random_state=SEED,
        )
        clf.fit(tr_feats, tr_labels)
        pred  = clf.predict(val_feats)
        score = f1_score(val_labels, pred, average="macro", zero_division=0)
        cv_scores.append(score)
        print(f"  Fold {fold+1}: {score:.4f}")

    print(f"\n5折 CV macro-F1: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
    print(f"对比无增强baseline: 0.5229")

if __name__ == "__main__":
    main()