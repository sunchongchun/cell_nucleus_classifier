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
import torchvision.transforms as T
import warnings
warnings.filterwarnings("ignore")

TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED      = 42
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

# 8种确定性TTA变换
# 细胞核无方向性，翻转和旋转都是合理的变换
TTA_TRANSFORMS = [
    T.Compose([T.Resize((224,224)), T.ToTensor(),
               T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    T.Compose([T.Resize((224,224)), T.RandomHorizontalFlip(p=1),
               T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    T.Compose([T.Resize((224,224)), T.RandomVerticalFlip(p=1),
               T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    T.Compose([T.Resize((224,224)), T.Lambda(lambda x: x.rotate(90)),
               T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    T.Compose([T.Resize((224,224)), T.Lambda(lambda x: x.rotate(180)),
               T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    T.Compose([T.Resize((224,224)), T.Lambda(lambda x: x.rotate(270)),
               T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    T.Compose([T.Resize((224,224)), T.RandomHorizontalFlip(p=1),
               T.Lambda(lambda x: x.rotate(90) if isinstance(x, Image.Image) else x),
               T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
    T.Compose([T.Resize((224,224)), T.RandomVerticalFlip(p=1),
               T.Lambda(lambda x: x.rotate(90) if isinstance(x, Image.Image) else x),
               T.ToTensor(), T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])]),
]

@torch.no_grad()
def extract_features_single(model, paths, tf):
    """用单一变换提取特征"""
    feats = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        x   = tf(img).unsqueeze(0).to(DEVICE)
        f   = F.normalize(model(x), dim=-1)
        feats.append(f.squeeze(0).cpu().numpy())
    return np.array(feats)

@torch.no_grad()
def extract_features_tta(model, paths):
    """8种变换取平均特征"""
    all_feats = []
    for i, tf in enumerate(TTA_TRANSFORMS):
        print(f"  TTA变换 {i+1}/8 ...")
        feats = extract_features_single(model, paths, tf)
        all_feats.append(feats)
    # 取平均后重新归一化
    avg = np.mean(all_feats, axis=0)
    avg = avg / np.linalg.norm(avg, axis=1, keepdims=True)
    return avg

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    print("加载 DINOv2 ViT-S/14 ...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
    model = model.to(DEVICE).eval()

    # 提取干净特征（对照组）
    print("\n提取干净特征（对照）...")
    feats_clean = extract_features_single(model, paths, TTA_TRANSFORMS[0])

    # 提取TTA特征
    print("\n提取TTA特征（8种变换平均）...")
    feats_tta = extract_features_tta(model, paths)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    clf = LogisticRegression(
        C=10.0, max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=SEED,
    )

    # 对照：干净特征CV
    from sklearn.model_selection import cross_val_score
    scores_clean = cross_val_score(clf, feats_clean, labels_int,
                                    cv=skf, scoring="f1_macro", n_jobs=-1)
    print(f"\n干净特征 CV macro-F1: {scores_clean.mean():.4f} ± {scores_clean.std():.4f}")

    # TTA特征CV
    scores_tta = cross_val_score(clf, feats_tta, labels_int,
                                  cv=skf, scoring="f1_macro", n_jobs=-1)
    print(f"TTA特征  CV macro-F1: {scores_tta.mean():.4f} ± {scores_tta.std():.4f}")
    print(f"\n提升: {scores_tta.mean() - scores_clean.mean():+.4f}")

if __name__ == "__main__":
    main()