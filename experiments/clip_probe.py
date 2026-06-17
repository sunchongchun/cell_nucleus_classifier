import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
import open_clip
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

@torch.no_grad()
def extract_clip_features(model, preprocess, paths):
    feats = []
    for p in tqdm(paths, desc="提取CLIP特征"):
        img = preprocess(Image.open(p).convert("RGB")).unsqueeze(0).to(DEVICE)
        f   = F.normalize(model.encode_image(img), dim=-1)
        feats.append(f.squeeze(0).cpu().numpy())
    return np.array(feats)

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    print("加载 CLIP ViT-L/14 ...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14",
        pretrained="C:/Users/lenovo/.cache/huggingface/hub/models--timm--vit_large_patch14_clip_224.openai/snapshots/main/open_clip_model.safetensors"
    )
    model = model.to(DEVICE).eval()

    print("\n提取CLIP图像特征 ...")
    feats = extract_clip_features(model, preprocess, paths)
    print(f"特征维度: {feats.shape}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # 搜索 LogReg C 值
    print("\n[LogReg] 搜索C值 ...")
    print(f"{'C':>10}  {'CV macro-F1':>12}  {'std':>8}")
    print("-" * 36)
    best_lr_c, best_lr_score = 1.0, -1.0
    for C in [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]:
        clf = LogisticRegression(
            C=C, max_iter=2000,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="multinomial",
            random_state=SEED,
        )
        scores = cross_val_score(clf, feats, labels_int,
                                  cv=skf, scoring="f1_macro", n_jobs=-1)
        print(f"{C:>10.3f}  {scores.mean():>12.4f}  {scores.std():>8.4f}")
        if scores.mean() > best_lr_score:
            best_lr_score = scores.mean()
            best_lr_c = C

    # 搜索 SVM C 值
    print(f"\n[SVM] 搜索C值 ...")
    print(f"{'C':>10}  {'CV macro-F1':>12}  {'std':>8}")
    print("-" * 36)
    best_svm_c, best_svm_score = 1.0, -1.0
    for C in [0.01, 0.1, 1.0, 5.0, 10.0, 50.0]:
        clf = SVC(
            C=C, kernel="rbf", gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=SEED,
        )
        scores = cross_val_score(clf, feats, labels_int,
                                  cv=skf, scoring="f1_macro", n_jobs=-1)
        print(f"{C:>10.2f}  {scores.mean():>12.4f}  {scores.std():>8.4f}")
        if scores.mean() > best_svm_score:
            best_svm_score = scores.mean()
            best_svm_c = C

    print(f"\n=== 结果汇总 ===")
    print(f"CLIP + LogReg 最优 C={best_lr_c}:   CV macro-F1 = {best_lr_score:.4f}")
    print(f"CLIP + SVM    最优 C={best_svm_c}:   CV macro-F1 = {best_svm_score:.4f}")
    print(f"DINOv2 + LogReg (之前最优):          CV macro-F1 = 0.5229")

if __name__ == "__main__":
    main()