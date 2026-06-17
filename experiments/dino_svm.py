import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.svm import SVC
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

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    print("加载 DINOv2 ViT-S/14 ...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=True)
    model = model.to(DEVICE).eval()

    print("\n提取特征 ...")
    feats = extract_features(model, paths)

    # 搜索 SVM 的 C 值
    C_values = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("\n搜索最优 SVM C 值 ...")
    print(f"{'C':>10}  {'CV macro-F1':>12}  {'std':>8}")
    print("-" * 36)

    best_c, best_score = 1.0, -1.0
    for C in C_values:
        clf = SVC(
            C=C,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=SEED,
        )
        from sklearn.model_selection import cross_val_score
        scores = cross_val_score(clf, feats, labels_int,
                                  cv=skf, scoring="f1_macro", n_jobs=-1)
        print(f"{C:>10.2f}  {scores.mean():>12.4f}  {scores.std():>8.4f}")
        if scores.mean() > best_score:
            best_score = scores.mean()
            best_c = C

    print(f"\n最优 SVM C={best_c}，CV macro-F1={best_score:.4f}")
    print(f"对比 LogReg 最优:       0.5229")

if __name__ == "__main__":
    main()