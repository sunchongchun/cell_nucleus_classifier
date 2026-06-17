import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import huggingface_hub
from peft import LoraConfig, get_peft_model
import warnings
warnings.filterwarnings("ignore")

TEST_DIR     = "data/test/test_shuffled"
TRAIN_DIR    = "data/train_few_shot"
MODEL_PATH   = "outputs/final_model.pth"
OUTPUT_CSV   = "submission.csv"
CLASSES      = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE   = 32
LORA_R       = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.1

print(f"Using device: {DEVICE}")

# ── 8种确定性TTA变换 ───────────────────────────────────────
TTA_TRANSFORMS = [
    A.Compose([A.Resize(224,224),
               A.Normalize(mean=(0.485,0.456,0.406),
                           std=(0.229,0.224,0.225)), ToTensorV2()]),
    A.Compose([A.Resize(224,224), A.HorizontalFlip(p=1),
               A.Normalize(mean=(0.485,0.456,0.406),
                           std=(0.229,0.224,0.225)), ToTensorV2()]),
    A.Compose([A.Resize(224,224), A.VerticalFlip(p=1),
               A.Normalize(mean=(0.485,0.456,0.406),
                           std=(0.229,0.224,0.225)), ToTensorV2()]),
    A.Compose([A.Resize(224,224), A.Rotate(limit=(90,90), p=1),
               A.Normalize(mean=(0.485,0.456,0.406),
                           std=(0.229,0.224,0.225)), ToTensorV2()]),
    A.Compose([A.Resize(224,224), A.Rotate(limit=(180,180), p=1),
               A.Normalize(mean=(0.485,0.456,0.406),
                           std=(0.229,0.224,0.225)), ToTensorV2()]),
    A.Compose([A.Resize(224,224), A.Rotate(limit=(270,270), p=1),
               A.Normalize(mean=(0.485,0.456,0.406),
                           std=(0.229,0.224,0.225)), ToTensorV2()]),
    A.Compose([A.Resize(224,224), A.HorizontalFlip(p=1), A.VerticalFlip(p=1),
               A.Normalize(mean=(0.485,0.456,0.406),
                           std=(0.229,0.224,0.225)), ToTensorV2()]),
    A.Compose([A.Resize(224,224), A.Transpose(p=1),
               A.Normalize(mean=(0.485,0.456,0.406),
                           std=(0.229,0.224,0.225)), ToTensorV2()]),
]

val_tf = TTA_TRANSFORMS[0]  # 干净变换

class ImgDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths     = paths
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = np.array(Image.open(self.paths[i]).convert("RGB"))
        return self.transform(image=img)["image"]

def load_paths(directory, pattern="*.png"):
    paths = sorted(list(Path(directory).glob(pattern)))
    return [str(p) for p in paths]

def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(CLASSES.index(cls))
    return paths, labels

def load_uni_lora():
    local_dir = huggingface_hub.snapshot_download(
        repo_id="MahmoodLab/uni",
        cache_dir="model_cache",
        token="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",
    )
    backbone = timm.create_model(
        "vit_large_patch16_224",
        img_size=224, patch_size=16,
        init_values=1e-5, num_classes=0,
        dynamic_img_size=True,
    )
    state = torch.load(Path(local_dir) / "pytorch_model.bin",
                        map_location="cpu")
    backbone.load_state_dict(state, strict=True)
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["qkv"], bias="none",
    )
    backbone = get_peft_model(backbone, lora_cfg)
    return backbone

class LoraClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head     = nn.Linear(1024, 5)
    def forward(self, x):
        return self.head(self.backbone(x))

def load_model():
    print(f"加载模型: {MODEL_PATH}")
    backbone = load_uni_lora()
    model    = LoraClassifier(backbone).to(DEVICE)
    ckpt     = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"模型加载成功（训练了 {ckpt['epochs_trained']} 轮）")
    return model

@torch.no_grad()
def get_logits(model, paths, transform):
    """提取原始 logits（未经 softmax）"""
    ds     = ImgDataset(paths, transform)
    loader = DataLoader(ds, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=0)
    all_logits = []
    for batch in tqdm(loader, desc="提取logits", leave=False):
        out = model(batch.to(DEVICE))
        all_logits.append(out.cpu())
    return torch.cat(all_logits, dim=0)  # (N, 5)

def find_best_temperature(model, train_paths, train_labels):
    """
    在训练集上用 NLL loss 搜索最优温度 T
    T > 1：软化概率（减少过度自信）
    T < 1：锐化概率
    """
    print("\n=== 温度缩放校准 ===")
    print("在训练集上搜索最优温度 T ...")

    logits = get_logits(model, train_paths, val_tf)  # (250, 5)
    labels = torch.tensor(train_labels)

    best_T, best_loss, best_f1 = 1.0, float('inf'), -1
    T_values = [0.5, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]

    print(f"{'T':>6}  {'NLL loss':>10}  {'train F1':>10}")
    print("-" * 32)

    for T in T_values:
        scaled_logits = logits / T
        loss = F.cross_entropy(scaled_logits, labels).item()
        preds = scaled_logits.argmax(1).numpy()
        f1 = f1_score(train_labels, preds, average="macro", zero_division=0)
        print(f"{T:>6.1f}  {loss:>10.4f}  {f1:>10.4f}")

        if loss < best_loss:
            best_loss = loss
            best_T    = T
            best_f1   = f1

    print(f"\n最优 T={best_T}，NLL loss={best_loss:.4f}，train F1={best_f1:.4f}")
    return best_T

@torch.no_grad()
def predict_tta_with_temperature(model, paths, temperature):
    """TTA + 温度缩放：8种变换的 logits 平均后除以T再softmax"""
    print(f"\n=== TTA预测（8种变换，温度T={temperature}）===")
    all_tta_logits = []

    for tta_idx, tf in enumerate(TTA_TRANSFORMS):
        print(f"  TTA {tta_idx+1}/8 ...")
        logits = get_logits(model, paths, tf)
        all_tta_logits.append(logits)

    # logits 平均后再除以温度
    avg_logits = torch.stack(all_tta_logits).mean(0)  # (N, 5)
    scaled     = avg_logits / temperature
    probs      = F.softmax(scaled, dim=-1).numpy()
    return probs

def main():
    le = LabelEncoder().fit(CLASSES)

    # 加载模型
    model = load_model()

    # 加载训练集（用于温度校准）
    train_paths, train_labels = load_train_data()

    # 加载测试集
    test_paths = load_paths(TEST_DIR)
    print(f"测试集: {len(test_paths)} 张")

    # 第一步：温度缩放校准
    best_T = find_best_temperature(model, train_paths, train_labels)

    # 第二步：TTA + 温度缩放预测
    probs = predict_tta_with_temperature(model, test_paths, best_T)
    preds = probs.argmax(1)

    print(f"\n预测分布:")
    for i, cls in enumerate(CLASSES):
        count = (preds == i).sum()
        print(f"  {cls}: {count} 张 ({100*count/len(preds):.1f}%)")

    # 生成 submission.csv
    filenames  = [Path(p).name for p in test_paths]
    labels_str = le.inverse_transform(preds)
    df = pd.DataFrame({"filename": filenames, "label": labels_str})
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✓ 已保存 {OUTPUT_CSV}，共 {len(df)} 行")

if __name__ == "__main__":
    main()