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
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
import timm
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import huggingface_hub
from peft import LoraConfig, get_peft_model
import warnings
warnings.filterwarnings("ignore")

TRAIN_DIR    = "data/train_few_shot"
CLASSES      = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED         = 42
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

LORA_R       = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.1
EPOCHS       = 100
LR           = 1e-4
BATCH_SIZE   = 16
PATIENCE     = 20
MIXUP_ALPHA  = 0.2    # Mixup 强度，越大混合越剧烈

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

def mixup_batch(imgs, labels, alpha, num_classes):
    """
    Mixup：对一个 batch 做混合
    随机生成混合比例 lam，把 batch 内的图片和标签两两混合
    返回混合后的图片和 soft 标签
    """
    lam = np.random.beta(alpha, alpha)
    batch_size = imgs.size(0)
    idx = torch.randperm(batch_size).to(imgs.device)

    mixed_imgs = lam * imgs + (1 - lam) * imgs[idx]

    # 把整数标签转成 one-hot，再做混合
    labels_onehot = F.one_hot(labels, num_classes).float()
    mixed_labels  = lam * labels_onehot + (1 - lam) * labels_onehot[idx]

    return mixed_imgs, mixed_labels

def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(cls)
    print(f"训练集: {len(paths)} 张")
    return paths, labels

def load_uni_lora():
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
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["qkv"],
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model.to(DEVICE)

class LoraClassifier(nn.Module):
    def __init__(self, backbone, num_classes=5):
        super().__init__()
        self.backbone = backbone
        self.head     = nn.Linear(1024, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))

def train_one_fold(model, tr_paths, tr_labels, val_paths, val_labels):
    tr_ds  = CellDataset(tr_paths,  tr_labels,  train_tf)
    val_ds = CellDataset(val_paths, val_labels, val_tf)
    tr_loader  = DataLoader(tr_ds,  batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Mixup 用 soft label，损失函数换成 KLDivLoss
    criterion_mixup = nn.KLDivLoss(reduction="batchmean")
    criterion_val   = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_f1, best_preds, no_improve = -1, None, 0

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        for imgs, labels in tr_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

            # 做 Mixup
            mixed_imgs, mixed_labels = mixup_batch(
                imgs, labels, MIXUP_ALPHA, len(CLASSES)
            )
            optimizer.zero_grad()
            out  = model(mixed_imgs)
            # KLDiv 需要 log_softmax 输入
            log_probs = F.log_softmax(out, dim=-1)
            loss = criterion_mixup(log_probs, mixed_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        # 验证不用 Mixup，正常预测
        model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                out = model(imgs.to(DEVICE))
                preds.extend(out.argmax(1).cpu().numpy())
                trues.extend(labels.numpy())

        f1 = f1_score(trues, preds, average="macro", zero_division=0)

        if f1 > best_f1:
            best_f1    = f1
            best_preds = preds[:]
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(tr_loader)
            print(f"    Epoch {epoch+1:>3}/{EPOCHS}  "
                  f"loss={avg_loss:.4f}  "
                  f"val F1={f1:.4f}  "
                  f"best={best_f1:.4f}  "
                  f"no_improve={no_improve}")

        if no_improve >= PATIENCE:
            print(f"    早停于 Epoch {epoch+1}，最佳 F1={best_f1:.4f}")
            break

    return best_preds, best_f1

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)
    paths = np.array(paths)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    all_preds = np.zeros(len(labels_int), dtype=int)
    f1_scores, ba_scores = [], []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(paths, labels_int)):
        print(f"\n=== Fold {fold+1}/5 ===")
        backbone = load_uni_lora()
        model    = LoraClassifier(backbone).to(DEVICE)

        preds, best_f1 = train_one_fold(
            model,
            paths[tr_idx].tolist(), labels_int[tr_idx].tolist(),
            paths[val_idx].tolist(), labels_int[val_idx].tolist(),
        )
        all_preds[val_idx] = preds
        ba = balanced_accuracy_score(labels_int[val_idx], preds)
        f1_scores.append(best_f1)
        ba_scores.append(ba)
        print(f"  Fold {fold+1} 结果: macro-F1={best_f1:.4f}  balanced-acc={ba:.4f}")

    print(f"\n=== LoRA v6 (Mixup) CV 结果 ===")
    print(f"macro-F1:          {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"balanced-accuracy: {np.mean(ba_scores):.4f} ± {np.std(ba_scores):.4f}")
    print(f"对比 LoRA v3:      macro-F1 = 0.6695")
    print(f"对比 UNI+LogReg:   macro-F1 = 0.5406")

    print(f"\n=== 每类详细表现 ===")
    print(classification_report(labels_int, all_preds,
                                 target_names=CLASSES, zero_division=0))

if __name__ == "__main__":
    main()