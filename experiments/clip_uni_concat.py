import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, normalize
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
import timm
from torchvision import transforms
import open_clip
import huggingface_hub
import warnings
warnings.filterwarnings("ignore")

TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED      = 42
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)),
])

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
    return model

def load_clip():
    print("加载 CLIP ViT-L/14 ...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14",
        pretrained="C:/Users/lenovo/.cache/huggingface/hub/models--timm--vit_large_patch14_clip_224.openai/snapshots/main/open_clip_model.safetensors"
    )
    model = model.to(DEVICE).eval()
    return model, preprocess

@torch.no_grad()
def extract_uni_features(model, paths):
    feats = []
    for p in tqdm(paths, desc="提取UNI特征"):
        img = Image.open(p).convert("RGB")
        x   = val_tf(img).unsqueeze(0).to(DEVICE)
        f   = F.normalize(model(x), dim=-1)
        feats.append(f.squeeze(0).cpu().numpy())
    return np.array(feats)

@torch.no_grad()
def extract_clip_features(model, preprocess, paths):
    feats = []
    for p in tqdm(paths, desc="提取CLIP特征"):
        img  = preprocess(Image.open(p).convert("RGB")).unsqueeze(0).to(DEVICE)
        feat = F.normalize(model.encode_image(img), dim=-1)
        feats.append(feat.squeeze(0).cpu().numpy())
    return np.array(feats)

def eval_concat(feats, labels_int, name, c_values=[0.1, 0.5, 1.0, 5.0, 10.0, 50.0]):
    """搜索最优C值并评估"""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    best_c, best_score = 1.0, -1.0

    print(f"\n{'C':>8}  {'macro-F1':>10}  {'std':>8}")
    print("-" * 32)
    for C in c_values:
        clf = LogisticRegression(
            C=C, max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="multinomial",
            random_state=SEED,
        )
        scores = cross_val_score(clf, feats, labels_int,
                                  cv=skf, scoring="f1_macro", n_jobs=-1)
        print(f"{C:>8.1f}  {scores.mean():>10.4f}  {scores.std():>8.4f}")
        if scores.mean() > best_score:
            best_score, best_c = scores.mean(), C

    # 最优C下的详细结果
    clf = LogisticRegression(
        C=best_c, max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=SEED,
    )
    all_preds = np.zeros(len(labels_int), dtype=int)
    f1_scores, ba_scores = [], []
    for fold, (tr_idx, val_idx) in enumerate(skf.split(feats, labels_int)):
        clf.fit(feats[tr_idx], labels_int[tr_idx])
        preds = clf.predict(feats[val_idx])
        all_preds[val_idx] = preds
        f1_scores.append(f1_score(labels_int[val_idx], preds,
                                   average="macro", zero_division=0))
        ba_scores.append(balanced_accuracy_score(labels_int[val_idx], preds))

    print(f"\n最优 C={best_c}")
    print(f"macro-F1:          {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"balanced-accuracy: {np.mean(ba_scores):.4f} ± {np.std(ba_scores):.4f}")
    print(classification_report(labels_int, all_preds,
                                  target_names=CLASSES, zero_division=0))
    return np.mean(f1_scores), np.mean(ba_scores)

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    # 提取特征
    uni_model  = load_uni()
    clip_model, clip_preprocess = load_clip()

    uni_feats  = extract_uni_features(uni_model, paths)
    clip_feats = extract_clip_features(clip_model, clip_preprocess, paths)

    print(f"\nUNI  特征维度: {uni_feats.shape}")   # (250, 1024)
    print(f"CLIP 特征维度: {clip_feats.shape}")    # (250, 768)

    # ── 方案1：直接拼接 ────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"方案1：UNI + CLIP 直接拼接（1792维）")
    print(f"{'='*50}")
    concat_feats = normalize(
        np.concatenate([uni_feats, clip_feats], axis=1)
    )
    f1_concat, ba_concat = eval_concat(concat_feats, labels_int, "concat")

    # ── 方案2：只用 UNI（对照）─────────────────────────────
    print(f"\n{'='*50}")
    print(f"方案2：只用 UNI（对照）")
    print(f"{'='*50}")
    f1_uni, ba_uni = eval_concat(uni_feats, labels_int, "uni_only")

    # ── 方案3：只用 CLIP（对照）───────────────────────────
    print(f"\n{'='*50}")
    print(f"方案3：只用 CLIP（对照）")
    print(f"{'='*50}")
    f1_clip, ba_clip = eval_concat(clip_feats, labels_int, "clip_only")

    # ── 汇总 ──────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"双特征拼接实验汇总")
    print(f"{'='*55}")
    print(f"{'方法':30}  {'macro-F1':>10}  {'bal-acc':>10}")
    print("-" * 55)
    print(f"{'UNI + CLIP 拼接':30}  {f1_concat:>10.4f}  {ba_concat:>10.4f}")
    print(f"{'UNI 单路':30}  {f1_uni:>10.4f}  {ba_uni:>10.4f}")
    print(f"{'CLIP 单路':30}  {f1_clip:>10.4f}  {ba_clip:>10.4f}")
    print(f"{'LoRA v8（参考）':30}  {'0.6934':>10}  {'0.6960':>10}")

if __name__ == "__main__":
    main()