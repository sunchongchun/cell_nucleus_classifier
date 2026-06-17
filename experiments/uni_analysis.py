import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (f1_score, balanced_accuracy_score,
                              classification_report, confusion_matrix)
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

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    model = load_uni()

    print("\n提取特征 ...")
    feats = extract_features(model, paths)

    clf = LogisticRegression(
        C=50.0, max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=SEED,
    )

    # 5折CV，收集所有验证集的预测结果
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    all_preds  = np.zeros(len(labels_int), dtype=int)
    all_labels = np.zeros(len(labels_int), dtype=int)

    f1_scores, ba_scores = [], []
    for fold, (tr_idx, val_idx) in enumerate(skf.split(feats, labels_int)):
        clf.fit(feats[tr_idx], labels_int[tr_idx])
        pred = clf.predict(feats[val_idx])
        all_preds[val_idx]  = pred
        all_labels[val_idx] = labels_int[val_idx]

        f1 = f1_score(labels_int[val_idx], pred, average="macro", zero_division=0)
        ba = balanced_accuracy_score(labels_int[val_idx], pred)
        f1_scores.append(f1)
        ba_scores.append(ba)
        print(f"  Fold {fold+1}: macro-F1={f1:.4f}  balanced-acc={ba:.4f}")

    print(f"\n=== 整体CV结果 ===")
    print(f"macro-F1:          {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"balanced-accuracy: {np.mean(ba_scores):.4f} ± {np.std(ba_scores):.4f}")

    print(f"\n=== 每类详细表现 ===")
    print(classification_report(all_labels, all_preds,
                                 target_names=CLASSES, zero_division=0))

    print(f"=== 混淆矩阵 ===")
    print("行=真实类别，列=预测类别")
    cm = confusion_matrix(all_labels, all_preds)
    header = "        " + "  ".join([f"{c:>8}" for c in CLASSES])
    print(header)
    for i, row in enumerate(cm):
        row_str = "  ".join([f"{v:>8}" for v in row])
        print(f"{CLASSES[i]:>8}  {row_str}")

if __name__ == "__main__":
    main()