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
import albumentations as A
from albumentations.pytorch import ToTensorV2
import huggingface_hub
from peft import LoraConfig, get_peft_model
import warnings
warnings.filterwarnings("ignore")

TRAIN_DIR      = "data/train_few_shot"
CLASSES        = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED           = 42
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

LORA_R         = 16
LORA_ALPHA     = 32
LORA_DROPOUT   = 0.1
SUPCON_EPOCHS  = 60
SUPCON_LR      = 1e-4
SUPCON_TEMP    = 0.07
WARMUP_EPOCHS  = 5
BATCH_SIZE     = 16
PATIENCE       = 15
HEAD_EPOCHS    = 50
HEAD_LR        = 1e-3
HEAD_PATIENCE  = 15
CLASS_WEIGHTS  = torch.tensor([1.0, 1.0, 1.5, 1.2, 1.2])

aug_tf = A.Compose([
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

class SupConDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths     = paths
        self.labels    = labels
        self.transform = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img   = np.array(Image.open(self.paths[i]).convert("RGB"))
        view1 = self.transform(image=img)["image"]
        view2 = self.transform(image=img)["image"]
        return view1, view2, self.labels[i]

class LinearDataset(Dataset):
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
    print(f"训练集: {len(paths)} 张")
    return paths, labels

def load_uni_lora():
    print("加载 UNI + LoRA ...")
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
    state = torch.load(Path(local_dir) / "pytorch_model.bin",
                        map_location="cpu")
    model.load_state_dict(state, strict=True)
    lora_cfg = LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["qkv"], bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model.to(DEVICE)

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        B = features.shape[0]
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(DEVICE)
        self_mask = torch.eye(B, dtype=torch.bool).to(DEVICE)
        mask = mask * (~self_mask).float()

        sim = torch.matmul(features, features.T) / self.temperature
        sim_max, _ = torch.max(sim, dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        # 非 inplace：用乘法屏蔽自身
        exp_sim = torch.exp(sim) * (~self_mask).float()

        pos   = (exp_sim * mask).sum(1)
        neg   = exp_sim.sum(1)
        valid = mask.sum(1) > 0
        loss  = torch.zeros(B).to(DEVICE)
        loss[valid] = -torch.log(pos[valid] / (neg[valid] + 1e-9))
        return loss.mean()

class SupConModel(nn.Module):
    def __init__(self, backbone, proj_dim=128):
        super().__init__()
        self.backbone  = backbone
        self.projector = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, proj_dim),
        )
    def forward(self, x):
        feat = self.backbone(x)
        proj = self.projector(feat)
        return F.normalize(proj, dim=-1)
    def get_features(self, x):
        return F.normalize(self.backbone(x), dim=-1)

class LinearClassifier(nn.Module):
    def __init__(self, feat_dim=1024, num_classes=5):
        super().__init__()
        self.fc = nn.Linear(feat_dim, num_classes)
    def forward(self, x):
        return self.fc(x)

def get_scheduler_with_warmup(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def train_supcon_stage(supcon_model, tr_paths, tr_labels):
    ds     = SupConDataset(tr_paths, tr_labels, aug_tf)
    loader = DataLoader(ds, batch_size=BATCH_SIZE,
                         shuffle=True, num_workers=0)
    criterion = SupConLoss(temperature=SUPCON_TEMP)
    optimizer = torch.optim.AdamW(supcon_model.parameters(),
                                   lr=SUPCON_LR, weight_decay=0.01)
    scheduler = get_scheduler_with_warmup(optimizer,
                                           WARMUP_EPOCHS, SUPCON_EPOCHS)
    best_loss, no_improve = float('inf'), 0

    for epoch in range(SUPCON_EPOCHS):
        supcon_model.train()
        total_loss = 0
        for v1, v2, labels in loader:
            v1, v2 = v1.to(DEVICE), v2.to(DEVICE)
            labels = labels.to(DEVICE)
            views  = torch.cat([v1, v2], dim=0)
            lbls   = torch.cat([labels, labels], dim=0)
            feats  = supcon_model(views)
            loss   = criterion(feats, lbls)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        avg_loss = total_loss / len(loader)
        if avg_loss < best_loss:
            best_loss  = avg_loss
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"    SupCon Epoch {epoch+1:>3}/{SUPCON_EPOCHS}  "
                  f"loss={avg_loss:.4f}  best={best_loss:.4f}  "
                  f"no_improve={no_improve}")

        if no_improve >= PATIENCE:
            print(f"    SupCon 早停于 Epoch {epoch+1}")
            break

    return supcon_model

def train_linear_stage(supcon_model, tr_paths, tr_labels,
                        val_paths, val_labels):
    for param in supcon_model.parameters():
        param.requires_grad = False
    supcon_model.eval()

    print("    提取训练集特征...")
    tr_feats, tr_lbls = [], []
    with torch.no_grad():
        for p, l in zip(tr_paths, tr_labels):
            img = np.array(Image.open(p).convert("RGB"))
            x   = val_tf(image=img)["image"].unsqueeze(0).to(DEVICE)
            f   = supcon_model.get_features(x).squeeze(0)
            tr_feats.append(f.cpu())
            tr_lbls.append(l)
    tr_feats = torch.stack(tr_feats)
    tr_lbls  = torch.tensor(tr_lbls)

    val_feats, val_lbls = [], []
    with torch.no_grad():
        for p, l in zip(val_paths, val_labels):
            img = np.array(Image.open(p).convert("RGB"))
            x   = val_tf(image=img)["image"].unsqueeze(0).to(DEVICE)
            f   = supcon_model.get_features(x).squeeze(0)
            val_feats.append(f.cpu())
            val_lbls.append(l)
    val_feats = torch.stack(val_feats)
    val_lbls  = torch.tensor(val_lbls)

    classifier = LinearClassifier(feat_dim=1024, num_classes=5).to(DEVICE)
    criterion  = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(DEVICE))
    optimizer  = torch.optim.AdamW(classifier.parameters(),
                                    lr=HEAD_LR, weight_decay=0.01)
    scheduler  = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=HEAD_EPOCHS)

    best_f1, best_preds, no_improve = -1, None, 0

    for epoch in range(HEAD_EPOCHS):
        perm = torch.randperm(len(tr_feats))
        classifier.train()
        total_loss = 0
        for i in range(0, len(tr_feats), BATCH_SIZE):
            idx    = perm[i:i+BATCH_SIZE]
            feats  = tr_feats[idx].to(DEVICE)
            labels = tr_lbls[idx].to(DEVICE)
            optimizer.zero_grad()
            loss   = criterion(classifier(feats), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        classifier.eval()
        with torch.no_grad():
            out   = classifier(val_feats.to(DEVICE))
            preds = out.argmax(1).cpu().numpy()
        f1 = f1_score(val_lbls.numpy(), preds,
                       average="macro", zero_division=0)

        if f1 > best_f1:
            best_f1    = f1
            best_preds = preds.tolist()
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0:
            print(f"    Head Epoch {epoch+1:>3}/{HEAD_EPOCHS}  "
                  f"val F1={f1:.4f}  best={best_f1:.4f}")

        if no_improve >= HEAD_PATIENCE:
            print(f"    Head 早停于 Epoch {epoch+1}")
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
        backbone     = load_uni_lora()
        supcon_model = SupConModel(backbone).to(DEVICE)

        tr_paths   = paths[tr_idx].tolist()
        tr_labels  = labels_int[tr_idx].tolist()
        val_paths  = paths[val_idx].tolist()
        val_labels = labels_int[val_idx].tolist()

        print("  [阶段1] SupCon 对比学习...")
        supcon_model = train_supcon_stage(supcon_model, tr_paths, tr_labels)

        print("  [阶段2] 线性分类头训练...")
        preds, best_f1 = train_linear_stage(
            supcon_model, tr_paths, tr_labels, val_paths, val_labels
        )

        all_preds[val_idx] = preds
        ba = balanced_accuracy_score(labels_int[val_idx], preds)
        f1_scores.append(best_f1)
        ba_scores.append(ba)
        print(f"  Fold {fold+1} 结果: macro-F1={best_f1:.4f}  "
              f"balanced-acc={ba:.4f}")

    print(f"\n=== SupCon CV 结果 ===")
    print(f"macro-F1:          {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"balanced-accuracy: {np.mean(ba_scores):.4f} ± {np.std(ba_scores):.4f}")
    print(f"对比 LoRA v8:      macro-F1 = 0.6934")

    print(f"\n=== 每类详细表现 ===")
    print(classification_report(labels_int, all_preds,
                                  target_names=CLASSES, zero_division=0))

if __name__ == "__main__":
    main()