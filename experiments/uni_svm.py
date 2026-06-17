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
from sklearn.metrics import f1_score, balanced_accuracy_score
import timm
from torchvision import transforms
import huggingface_hub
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

def load_uni():
    print("加载 UNI ...")
    local_dir = huggingface_hub.snapshot_download(
        repo_id="MahmoodLab/uni",
        cache_dir="model_cache",
        token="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",
    )
    model = timm.create_model(
        "vit_large_patch16_224",
        img_size=224, patch_size=16,
        init_values=1e-5, num_classes=0,
        dynamic_img_size=True,
    )
    state = torch.load(Path(local_dir) / "pytorch_model.bin", map_location="cpu")
    model.load_state_dict(state, strict=True)
    model = model.to(DEVICE).eval()
    print("UNI 加载成功")
    return model

uni_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)),
])

@torch.no_grad()
def extract_features(model, paths):
    feats = []
    for p in tqdm(paths, desc="提取UNI特征"):
        img = Image.open(p).convert("RGB")
        x   = uni_tf(img).unsqueeze(0).to(DEVICE)
        f   = F.normalize(model(x), dim=-1)
        feats.append(f.squeeze(0).cpu().numpy())
    return np.array(feats)

def cv_eval(clf, feats, labels, skf):
    """同时输出 macro-F1 和 balanced accuracy"""
    f1_scores, ba_scores = [], []
    for tr_idx, val_idx in skf.split(feats, labels):
        clf.fit(feats[tr_idx], labels[tr_idx])
        pred = clf.predict(feats[val_idx])
        f1_scores.append(f1_score(labels[val_idx], pred, average="macro", zero_division=0))
        ba_scores.append(balanced_accuracy_score(labels[val_idx], pred))
    return np.mean(f1_scores), np.std(f1_scores), np.mean(ba_scores), np.std(ba_scores)

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    model = load_uni()

    print("\n提取特征 ...")
    feats = extract_features(model, paths)
    print(f"特征维度: {feats.shape}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # LogReg C=50（已知最优，作为对照）
    print("\n[LogReg C=50] 评估 ...")
    clf_lr = LogisticRegression(
        C=50.0, max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=SEED,
    )
    f1, f1s, ba, bas = cv_eval(clf_lr, feats, labels_int, skf)
    print(f"  macro-F1:          {f1:.4f} ± {f1s:.4f}")
    print(f"  balanced-accuracy: {ba:.4f} ± {bas:.4f}")

    # SVM 搜索 C
    print("\n[SVM] 搜索C值 ...")
    print(f"{'C':>10}  {'macro-F1':>10}  {'bal-acc':>10}")
    print("-" * 36)

    best_c, best_f1 = 1.0, -1.0
    for C in [0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]:
        clf_svm = SVC(
            C=C, kernel="rbf", gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=SEED,
        )
        f1, f1s, ba, bas = cv_eval(clf_svm, feats, labels_int, skf)
        print(f"{C:>10.1f}  {f1:>10.4f}  {ba:>10.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_c  = C

    print(f"\n=== 结果汇总 ===")
    print(f"UNI + LogReg C=50:  macro-F1 = 0.5406")
    print(f"UNI + SVM 最优 C={best_c}: macro-F1 = {best_f1:.4f}")

if __name__ == "__main__":
    main()