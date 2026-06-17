import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import huggingface_hub
from peft import LoraConfig, get_peft_model
import warnings
warnings.filterwarnings("ignore")

TRAIN_DIR     = "data/train_few_shot"
CLASSES       = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED          = 42
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

LORA_R        = 16
LORA_ALPHA    = 32
LORA_DROPOUT  = 0.1
EPOCHS        = 100
LR            = 1e-4
WARMUP_EPOCHS = 5
BATCH_SIZE    = 16
PATIENCE      = 20
CLASS_WEIGHTS = torch.tensor([1.0, 1.0, 1.5, 1.2, 1.2])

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
    ToTensorV2(),
])

val_tf = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485,0.456,0.406),
                std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

class CellDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths     = paths
        self.labels    = labels
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = np.array(Image.open(self.paths[i]).convert("RGB"))
        return self.transform(image=img)["image"], self.labels[i]

def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(cls)
    return paths, labels

def load_uni_lora():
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
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["qkv"], bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    return model.to(DEVICE)

class LoraClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head     = nn.Linear(1024, 5)
    def forward(self, x):
        return self.head(self.backbone(x))

def get_scheduler_with_warmup(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)
    paths = np.array(paths)

    # 单折训练，同时记录训练集和验证集每轮的F1
    # 用第1折作为代表
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr_idx, val_idx = list(skf.split(paths, labels_int))[0]

    print(f"训练集: {len(tr_idx)} 张，验证集: {len(val_idx)} 张")

    tr_ds  = CellDataset(paths[tr_idx].tolist(), labels_int[tr_idx].tolist(), train_tf)
    val_ds = CellDataset(paths[val_idx].tolist(), labels_int[val_idx].tolist(), val_tf)
    # 训练集评估用干净变换
    tr_eval_ds = CellDataset(paths[tr_idx].tolist(), labels_int[tr_idx].tolist(), val_tf)

    tr_loader      = DataLoader(tr_ds,      batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader     = DataLoader(val_ds,     batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    tr_eval_loader = DataLoader(tr_eval_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print("加载 UNI ...")
    backbone = load_uni_lora()
    model    = LoraClassifier(backbone).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = get_scheduler_with_warmup(optimizer, WARMUP_EPOCHS, EPOCHS)

    print(f"\n{'Epoch':>6}  {'train F1':>10}  {'val F1':>10}  {'gap':>8}")
    print("-" * 40)

    best_f1, no_improve = -1, 0

    for epoch in range(EPOCHS):
        model.train()
        for imgs, labels in tr_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(imgs), labels).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            # 训练集 F1
            tr_preds, tr_trues = [], []
            for imgs, labels in tr_eval_loader:
                out = model(imgs.to(DEVICE))
                tr_preds.extend(out.argmax(1).cpu().numpy())
                tr_trues.extend(labels.numpy())
            tr_f1 = f1_score(tr_trues, tr_preds, average="macro", zero_division=0)

            # 验证集 F1
            val_preds, val_trues = [], []
            for imgs, labels in val_loader:
                out = model(imgs.to(DEVICE))
                val_preds.extend(out.argmax(1).cpu().numpy())
                val_trues.extend(labels.numpy())
            val_f1 = f1_score(val_trues, val_preds, average="macro", zero_division=0)

        gap = tr_f1 - val_f1
        if (epoch + 1) % 5 == 0:
            print(f"{epoch+1:>6}  {tr_f1:>10.4f}  {val_f1:>10.4f}  {gap:>+8.4f}")

        if val_f1 > best_f1:
            best_f1    = val_f1
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= PATIENCE:
            print(f"早停于 Epoch {epoch+1}")
            break

    print(f"\n结论：train-val gap = {gap:+.4f}")
    print(f"gap < 0.10 说明过拟合不严重")
    print(f"gap > 0.20 说明明显过拟合")

if __name__ == "__main__":
    main()