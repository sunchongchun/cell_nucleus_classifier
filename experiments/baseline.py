import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
import warnings
warnings.filterwarnings("ignore")

# ── 配置 ──────────────────────────────────────────────────
TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED      = 42
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ── 加载数据路径 ───────────────────────────────────────────
def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(cls)
    print(f"训练集: {len(paths)} 张")
    return paths, labels

# ── 加载 DINOv2 ────────────────────────────────────────────
def load_dino():
    print("加载 DINOv2 ViT-S/14 ...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
    model = model.to(DEVICE).eval()
    return model

# ── 提取特征 ───────────────────────────────────────────────
import torchvision.transforms as T

clean_tf = T.Compose([
    T.Resize((224, 224), interpolation=T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std =[0.229, 0.224, 0.225]),
])

@torch.no_grad()
def extract_features(model, paths):
    feats = []
    for p in tqdm(paths, desc="提取特征"):
        img = Image.open(p).convert("RGB")
        x   = clean_tf(img).unsqueeze(0).to(DEVICE)
        f   = F.normalize(model(x), dim=-1)
        feats.append(f.squeeze(0).cpu().numpy())
    return np.array(feats)

# ── 主流程 ─────────────────────────────────────────────────
def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    model = load_dino()

    print("\n提取训练集特征 ...")
    feats = extract_features(model, paths)
    print(f"特征维度: {feats.shape}")

    # LogReg
    print("\n训练 Logistic Regression ...")
    clf = LogisticRegression(
        C=1.0, max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=SEED,
    )
    clf.fit(feats, labels_int)

    # 5折交叉验证评估
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(clf, feats, labels_int,
                              cv=skf, scoring="f1_macro", n_jobs=-1)
    print(f"\n5折 CV macro-F1: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"各折: {[round(s,4) for s in scores]}")

    # 训练集自评（有泄漏仅供参考）
    pred = clf.predict(feats)
    print(f"\n训练集自评 macro-F1:          {f1_score(labels_int, pred, average='macro'):.4f}")
    print(f"训练集自评 balanced-accuracy: {balanced_accuracy_score(labels_int, pred):.4f}")
    print("\n", classification_report(labels_int, pred, target_names=CLASSES))

if __name__ == "__main__":
    main()