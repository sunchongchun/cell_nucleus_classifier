import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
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

# 提取这几层的 [CLS] token
# UNI ViT-L 共24层，取第8、12、16、20、24层（最后一层）
EXTRACT_LAYERS = [8, 12, 16, 20, 24]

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

@torch.no_grad()
def extract_multilayer_features(model, paths, layers):
    """
    提取指定层的 [CLS] token 并拼接
    UNI ViT-L 的 blocks 索引从0开始，共24层
    layers=[8,12,16,20,24] 对应 blocks[7], blocks[11], blocks[15], blocks[19], 最后输出
    """
    all_feats = []

    for p in tqdm(paths, desc=f"提取多层特征(层{layers})"):
        img = Image.open(p).convert("RGB")
        x   = val_tf(img).unsqueeze(0).to(DEVICE)

        layer_feats = []
        # 手动前向传播，在指定层截取特征
        # timm ViT 的结构：patch_embed → pos_embed → blocks → norm → head
        out = model.patch_embed(x)
        out = model._pos_embed(out)
        out = model.patch_drop(out)
        out = model.norm_pre(out)

        for i, block in enumerate(model.blocks):
            out = block(out)
            layer_idx = i + 1  # 1-indexed
            if layer_idx in layers:
                # [CLS] token 是第0个位置
                cls_token = out[:, 0, :]           # (1, 1024)
                cls_norm  = F.normalize(cls_token, dim=-1)
                layer_feats.append(cls_norm.squeeze(0).cpu())

        # 拼接所有层的特征
        concat = torch.cat(layer_feats, dim=0)     # (1024 * len(layers),)
        concat = F.normalize(concat, dim=-1)        # 整体归一化
        all_feats.append(concat.numpy())

    return np.array(all_feats)

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    model = load_uni()

    # ── 对比不同层组合 ─────────────────────────────────────
    layer_configs = [
        [24],                    # 只用最后一层（baseline）
        [20, 24],                # 最后两层
        [16, 20, 24],            # 最后三层
        [12, 16, 20, 24],        # 最后四层
        [8, 12, 16, 20, 24],     # 五层
        [6, 12, 18, 24],         # 均匀四层
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("\n搜索最优层组合 ...")
    print(f"{'层配置':30}  {'特征维度':>8}  {'macro-F1':>10}  {'std':>8}")
    print("-" * 65)

    best_score, best_config, best_feats = -1, None, None

    for layers in layer_configs:
        feats = extract_multilayer_features(model, paths, layers)
        feat_dim = feats.shape[1]

        clf = LogisticRegression(
            C=50.0, max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="multinomial",
            random_state=SEED,
        )
        scores = cross_val_score(clf, feats, labels_int,
                                  cv=skf, scoring="f1_macro", n_jobs=-1)
        avg = scores.mean()
        print(f"{str(layers):30}  {feat_dim:>8}  {avg:>10.4f}  {scores.std():>8.4f}")

        if avg > best_score:
            best_score  = avg
            best_config = layers
            best_feats  = feats

    print(f"\n最优层配置: {best_config}，macro-F1={best_score:.4f}")
    print(f"对比单层UNI+LogReg:  0.5406")
    print(f"对比 LoRA v8:        0.6934")

    # ── 最优配置下的详细分析 ──────────────────────────────
    print(f"\n=== 最优配置详细分析 ===")
    clf = LogisticRegression(
        C=50.0, max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=SEED,
    )

    all_preds  = np.zeros(len(labels_int), dtype=int)
    f1_scores, ba_scores = [], []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(best_feats, labels_int)):
        clf.fit(best_feats[tr_idx], labels_int[tr_idx])
        preds = clf.predict(best_feats[val_idx])
        all_preds[val_idx] = preds
        f1 = f1_score(labels_int[val_idx], preds, average="macro", zero_division=0)
        ba = balanced_accuracy_score(labels_int[val_idx], preds)
        f1_scores.append(f1)
        ba_scores.append(ba)
        print(f"  Fold {fold+1}: macro-F1={f1:.4f}  balanced-acc={ba:.4f}")

    print(f"\nmacro-F1:          {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"balanced-accuracy: {np.mean(ba_scores):.4f} ± {np.std(ba_scores):.4f}")

    print(f"\n=== 每类详细表现 ===")
    print(classification_report(labels_int, all_preds,
                                 target_names=CLASSES, zero_division=0))

if __name__ == "__main__":
    main()