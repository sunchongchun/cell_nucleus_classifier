import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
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

# 干净变换（测试/验证用）
clean_tf = T.Compose([
    T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])

# 医学细胞核专用增强
medical_aug = A.Compose([
    A.Resize(224, 224),
    A.RandomRotate90(p=1.0),           # 细胞核无方向性，90度旋转完全合理
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=45, p=0.8),
    A.HueSaturationValue(             # 模拟H&E染色批次差异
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
    A.ElasticTransform(               # 模拟组织切片轻微形变
        alpha=30, sigma=5, p=0.4
    ),
    A.GaussianBlur(blur_limit=(3, 5), p=0.3),
    A.GaussNoise(var_limit=(5, 25), p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

@torch.no_grad()
def extract_features_clean(model, paths):
    """干净特征，用于验证集评估"""
    feats = []
    for p in tqdm(paths, desc="提取干净特征"):
        img = Image.open(p).convert("RGB")
        x   = clean_tf(img).unsqueeze(0).to(DEVICE)
        f   = F.normalize(model(x), dim=-1)
        feats.append(f.squeeze(0).cpu().numpy())
    return np.array(feats)

@torch.no_grad()
def extract_features_aug(model, paths, aug_times):
    """增强特征，每张图生成aug_times个变体，用于训练"""
    feats, labels_aug = [], []
    for idx, p in enumerate(tqdm(paths, desc=f"提取增强特征 ×{aug_times}")):
        img_np = np.array(Image.open(p).convert("RGB"))
        # 1次干净 + (aug_times-1)次增强
        imgs = []
        x_clean = clean_tf(Image.fromarray(img_np)).unsqueeze(0).to(DEVICE)
        f = F.normalize(model(x_clean), dim=-1)
        imgs.append(f.squeeze(0).cpu().numpy())
        for _ in range(aug_times - 1):
            aug = medical_aug(image=img_np)["image"]
            x   = aug.unsqueeze(0).to(DEVICE)
            f   = F.normalize(model(x), dim=-1)
            imgs.append(f.squeeze(0).cpu().numpy())
        feats.extend(imgs)
    return np.array(feats)

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    print("加载 DINOv2 ViT-S/14 ...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
    model = model.to(DEVICE).eval()

    # 提取增强后的训练特征
    print(f"\n提取增强训练特征 (×{AUG_TIMES}) ...")
    feats_aug = extract_features_aug(model, paths, AUG_TIMES)
    labels_aug = np.array(labels_int.tolist() * AUG_TIMES)
    print(f"增强后训练集大小: {feats_aug.shape}")  # (7500, 384)

    # 提取干净特征（CV评估用）
    print("\n提取干净验证特征 ...")
    feats_clean = extract_features_clean(model, paths)

    # 用最优 C=10 训练
    clf = LogisticRegression(
        C=10.0, max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=SEED,
    )

    # 在增强数据上训练，在干净特征上CV评估
    # 注意：这里CV的训练折用增强数据，验证折用干净数据
    print("\n5折CV评估（训练折用增强，验证折用干净特征）...")
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import f1_score
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(feats_clean, labels_int)):
        # 训练折：取增强数据中对应索引的所有增强版本
        tr_feats_list, tr_labels_list = [], []
        for i in tr_idx:
            for k in range(AUG_TIMES):
                tr_feats_list.append(feats_aug[i + k * len(paths)])
                tr_labels_list.append(labels_int[i])
        tr_feats  = np.array(tr_feats_list)
        tr_labels = np.array(tr_labels_list)

        # 验证折：用干净特征
        val_feats  = feats_clean[val_idx]
        val_labels = labels_int[val_idx]

        clf.fit(tr_feats, tr_labels)
        pred = clf.predict(val_feats)
        score = f1_score(val_labels, pred, average="macro", zero_division=0)
        cv_scores.append(score)
        print(f"  Fold {fold+1}: {score:.4f}")

    print(f"\n5折 CV macro-F1: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")
    print(f"对比baseline(无增强): 0.5229")

if __name__ == "__main__":
    main()