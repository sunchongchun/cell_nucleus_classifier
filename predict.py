# predict.py
# 加载训练好的模型，对测试集预测，生成 submission.csv
# 支持伪标签：若 USE_PSEUDO=True，先用高置信度预测扩充训练集再重训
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
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import huggingface_hub
from peft import LoraConfig, get_peft_model
import warnings
warnings.filterwarnings("ignore")

# ── 路径配置 ───────────────────────────────────────────────
TRAIN_DIR    = "data/train_few_shot"
TEST_DIR = "data/test/test_shuffled"             # 测试集图片目录
MODEL_PATH   = "outputs/final_model.pth"
OUTPUT_CSV   = "submission.csv"
CLASSES      = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# ── 伪标签开关 ─────────────────────────────────────────────
USE_PSEUDO = False   # 是否使用伪标签
PSEUDO_THRESHOLD  = 0.95    # 置信度阈值，只有 softmax 最大值 > 0.95 才加入
PSEUDO_EPOCHS     = 30      # 伪标签后再训练多少轮

# ── 模型配置（需和训练时一致）──────────────────────────────
LORA_R       = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.1
BATCH_SIZE   = 32
CLASS_WEIGHTS = torch.tensor([1.0, 1.0, 1.5, 1.2, 1.2])

print(f"Using device: {DEVICE}")

val_tf = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485,0.456,0.406),
                std=(0.229,0.224,0.225)),
    A.pytorch.ToTensorV2(),
])

train_tf = A.Compose([
    A.Resize(224, 224),
    A.RandomRotate90(p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=45, p=0.8),
    A.HueSaturationValue(hue_shift_limit=10,
                          sat_shift_limit=20,
                          val_shift_limit=15, p=0.7),
    A.RandomBrightnessContrast(brightness_limit=0.2,
                                contrast_limit=0.3, p=0.7),
    A.ElasticTransform(alpha=30, sigma=5, p=0.4),
    A.GaussianBlur(blur_limit=(3,5), p=0.3),
    A.GaussNoise(var_limit=(5,25), p=0.3),
    A.Normalize(mean=(0.485,0.456,0.406),
                std=(0.229,0.224,0.225)),
    A.pytorch.ToTensorV2(),
])

class ImageDataset(Dataset):
    def __init__(self, paths, labels=None, transform=None):
        self.paths     = paths
        self.labels    = labels
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = np.array(Image.open(self.paths[i]).convert("RGB"))
        x   = self.transform(image=img)["image"]
        if self.labels is not None:
            return x, self.labels[i]
        return x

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
    """加载训练好的模型"""
    print(f"加载模型: {MODEL_PATH}")
    backbone = load_uni_lora()
    model    = LoraClassifier(backbone).to(DEVICE)
    ckpt     = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"模型加载成功（训练了 {ckpt['epochs_trained']} 轮）")
    return model

@torch.no_grad()
def predict_probs(model, paths, transform):
    """返回 (N, 5) softmax 概率矩阵"""
    ds     = ImageDataset(paths, transform=transform)
    loader = DataLoader(ds, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=0)
    all_probs = []
    for batch in tqdm(loader, desc="预测中"):
        out   = model(batch.to(DEVICE))
        probs = F.softmax(out, dim=-1).cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)

def load_test_paths():
    """加载测试集路径，按文件名排序"""
    test_dir = Path(TEST_DIR)
    paths = sorted(list(test_dir.glob("*.png")) +
                   list(test_dir.glob("*.jpg")))
    paths = [str(p) for p in paths]
    print(f"测试集: {len(paths)} 张")
    return paths

def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(CLASSES.index(cls))
    return paths, labels

def get_scheduler_with_warmup(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def pseudo_label_finetune(model, train_paths, train_labels,
                           pseudo_paths, pseudo_labels):
    """用伪标签数据继续微调模型"""
    all_paths  = train_paths + pseudo_paths
    all_labels = train_labels + pseudo_labels
    print(f"\n伪标签微调: 原始{len(train_paths)}张 + "
          f"伪标签{len(pseudo_paths)}张 = {len(all_paths)}张")

    ds     = ImageDataset(all_paths, all_labels, train_tf)
    loader = DataLoader(ds, batch_size=BATCH_SIZE,
                         shuffle=True, num_workers=0)

    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=5e-5, weight_decay=0.01)
    scheduler = get_scheduler_with_warmup(optimizer, 3, PSEUDO_EPOCHS)

    model.train()
    for epoch in range(PSEUDO_EPOCHS):
        total_loss = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            print(f"  Pseudo Epoch {epoch+1}/{PSEUDO_EPOCHS}  "
                  f"loss={total_loss/len(loader):.4f}")

    model.eval()
    return model

def main():
    le = LabelEncoder().fit(CLASSES)

    # ── 加载模型 ──────────────────────────────────────────
    model = load_model()

    # ── 加载测试集 ────────────────────────────────────────
    test_paths = load_test_paths()

    # ── 第一轮预测 ────────────────────────────────────────
    print("\n第一轮预测...")
    probs = predict_probs(model, test_paths, val_tf)
    preds = probs.argmax(1)
    confidence = probs.max(1)

    print(f"\n预测分布:")
    for i, cls in enumerate(CLASSES):
        count = (preds == i).sum()
        print(f"  {cls}: {count} 张")

    # ── 伪标签（可选）────────────────────────────────────
    if USE_PSEUDO:
        high_conf_mask = confidence > PSEUDO_THRESHOLD
        n_pseudo = high_conf_mask.sum()
        print(f"\n置信度 > {PSEUDO_THRESHOLD} 的样本: {n_pseudo} 张")

        if n_pseudo > 50:   # 至少50张才值得做伪标签
            pseudo_paths  = [test_paths[i] for i in
                              np.where(high_conf_mask)[0]]
            pseudo_labels = preds[high_conf_mask].tolist()

            # 伪标签类别分布
            print("伪标签分布:")
            for i, cls in enumerate(CLASSES):
                count = pseudo_labels.count(i)
                print(f"  {cls}: {count} 张")

            train_paths, train_labels = load_train_data()
            model = pseudo_label_finetune(
                model, train_paths, train_labels,
                pseudo_paths, pseudo_labels
            )

            # 第二轮预测
            print("\n第二轮预测（伪标签后）...")
            probs = predict_probs(model, test_paths, val_tf)
            preds = probs.argmax(1)

            print(f"\n第二轮预测分布:")
            for i, cls in enumerate(CLASSES):
                count = (preds == i).sum()
                print(f"  {cls}: {count} 张")
        else:
            print(f"高置信度样本不足50张，跳过伪标签")

    # ── 生成 submission.csv ───────────────────────────────
    filenames   = [Path(p).name for p in test_paths]
    labels_str  = le.inverse_transform(preds)
    df = pd.DataFrame({"filename": filenames, "label": labels_str})
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n✓ 已保存 {OUTPUT_CSV}，共 {len(df)} 行")
    print(df["label"].value_counts().to_string())

if __name__ == "__main__":
    main()