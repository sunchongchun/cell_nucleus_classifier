import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
import timm
from torchvision import transforms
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
    print("加载 UNI 病理学模型 ...")
    import huggingface_hub
    local_dir = huggingface_hub.snapshot_download(
        repo_id="MahmoodLab/uni",
        cache_dir="model_cache",
        token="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",
    )
    model = timm.create_model(
        "vit_large_patch16_224",
        img_size=224,
        patch_size=16,
        init_values=1e-5,
        num_classes=0,
        dynamic_img_size=True,
    )
    state = torch.load(
        Path(local_dir) / "pytorch_model.bin",
        map_location="cpu"
    )
    model.load_state_dict(state, strict=True)
    model = model.to(DEVICE).eval()
    print("UNI 加载成功")
    return model

# UNI 官方推荐预处理
uni_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),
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
    print(f"特征维度: {feats.shape}")  # 应该是 (250, 1024)

    # 搜索最优 C
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    print("\n搜索最优 C 值 ...")
    print(f"{'C':>10}  {'CV macro-F1':>12}  {'std':>8}")
    print("-" * 36)

    best_c, best_score = 1.0, -1.0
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
        if scores.mean() > best_score:
            best_score = scores.mean()
            best_c = C

    print(f"\n=== 结果汇总 ===")
    print(f"UNI + LogReg 最优 C={best_c}:        CV macro-F1 = {best_score:.4f}")
    print(f"DINOv2 + LogReg (之前最优):           CV macro-F1 = 0.5229")

if __name__ == "__main__":
    main()