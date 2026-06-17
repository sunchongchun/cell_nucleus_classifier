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
import warnings
warnings.filterwarnings("ignore")

TRAIN_DIR    = "data/train_few_shot"
CLASSES      = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED         = 42
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ── Episode 超参 ───────────────────────────────────────────
N_WAY        = 5      # 每个episode包含5个类
N_SUPPORT    = 8      # 每类8张作为support set
N_QUERY      = 8      # 每类8张作为query set
N_EPISODES   = 200    # 每轮训练的episode数
EPOCHS       = 30     # 训练轮数
LR           = 1e-4
WARMUP_EPOCHS = 5
PATIENCE     = 10     # 早停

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

def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(cls)
    print(f"训练集: {len(paths)} 张")
    return paths, labels

def load_uni_backbone():
    """加载 UNI，不加 LoRA，作为特征提取器微调"""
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

    # 只解冻最后4层，其余冻结
    for param in model.parameters():
        param.requires_grad = False
    for block in model.blocks[-4:]:
        for param in block.parameters():
            param.requires_grad = True
    for param in model.norm.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    return model.to(DEVICE)

class EpisodeDataset:
    """
    Episode 采样器：每次采样一个 N-way K-shot episode
    从给定的图片路径和标签中随机采样
    """
    def __init__(self, paths, labels_int, transform):
        self.transform  = transform
        # 按类别组织
        self.class_data = {}
        for p, l in zip(paths, labels_int):
            if l not in self.class_data:
                self.class_data[l] = []
            self.class_data[l].append(p)

    def load_img(self, path):
        img = np.array(Image.open(path).convert("RGB"))
        return self.transform(image=img)["image"]

    def sample_episode(self, n_way, n_support, n_query):
        """采样一个 episode，返回 support 和 query 张量"""
        classes = list(self.class_data.keys())
        ep_classes = np.random.choice(classes, n_way, replace=False)

        support_imgs, support_labels = [], []
        query_imgs,   query_labels   = [], []

        for local_label, cls in enumerate(ep_classes):
            imgs = self.class_data[cls]
            chosen = np.random.choice(len(imgs),
                                       n_support + n_query, replace=False)
            for i, idx in enumerate(chosen):
                img = self.load_img(imgs[idx])
                if i < n_support:
                    support_imgs.append(img)
                    support_labels.append(local_label)
                else:
                    query_imgs.append(img)
                    query_labels.append(local_label)

        support = torch.stack(support_imgs)   # (n_way*n_support, C, H, W)
        query   = torch.stack(query_imgs)     # (n_way*n_query,   C, H, W)
        s_labels = torch.tensor(support_labels)
        q_labels = torch.tensor(query_labels)
        return support, s_labels, query, q_labels


def prototypical_loss(support_feats, support_labels,
                       query_feats,   query_labels, n_way):
    """
    计算原型网络损失：
    1. 每类 support 特征取平均得到原型
    2. 计算 query 到每个原型的欧氏距离
    3. 用负距离做 softmax 分类
    """
    prototypes = []
    for c in range(n_way):
        mask = support_labels == c
        proto = support_feats[mask].mean(0)
        prototypes.append(proto)
    prototypes = torch.stack(prototypes)  # (n_way, D)

    # 计算欧氏距离
    dists = torch.cdist(query_feats, prototypes)  # (n_query, n_way)
    log_probs = F.log_softmax(-dists, dim=1)

    loss = F.nll_loss(log_probs, query_labels.to(query_feats.device))
    preds = log_probs.argmax(1)
    acc   = (preds == query_labels.to(query_feats.device)).float().mean()
    return loss, preds, acc


def get_scheduler_with_warmup(optimizer, warmup_epochs, total_epochs):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_fold(backbone, tr_paths, tr_labels,
                   val_paths, val_labels):
    tr_ep  = EpisodeDataset(tr_paths,  tr_labels,  train_tf)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, backbone.parameters()),
        lr=LR, weight_decay=0.01
    )
    scheduler = get_scheduler_with_warmup(optimizer, WARMUP_EPOCHS, EPOCHS)

    best_f1, best_preds, no_improve = -1, None, 0

    for epoch in range(EPOCHS):
        # ── 训练：跑 N_EPISODES 个 episode ──────────────────
        backbone.train()
        total_loss, total_acc = 0, 0
        for _ in range(N_EPISODES):
            support, s_labels, query, q_labels = tr_ep.sample_episode(
                N_WAY, N_SUPPORT, N_QUERY
            )
            support = support.to(DEVICE)
            query   = query.to(DEVICE)

            s_feats = F.normalize(backbone(support), dim=-1)
            q_feats = F.normalize(backbone(query),   dim=-1)

            loss, _, acc = prototypical_loss(
                s_feats, s_labels, q_feats, q_labels, N_WAY
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_acc  += acc.item()
        scheduler.step()

        # ── 验证：用全量训练集作为 support，验证集作为 query ──
        backbone.eval()
        with torch.no_grad():
            # 计算每类原型（全量训练集）
            prototypes = []
            for c in range(len(CLASSES)):
                cls_paths = [tr_paths[i] for i in range(len(tr_paths))
                              if tr_labels[i] == c]
                feats = []
                for p in cls_paths:
                    img = np.array(Image.open(p).convert("RGB"))
                    x   = val_tf(image=img)["image"].unsqueeze(0).to(DEVICE)
                    f   = F.normalize(backbone(x), dim=-1)
                    feats.append(f.squeeze(0))
                proto = torch.stack(feats).mean(0)
                prototypes.append(F.normalize(proto, dim=-1))
            prototypes = torch.stack(prototypes)  # (5, D)

            # 预测验证集
            preds, trues = [], []
            for p, true_label in zip(val_paths, val_labels):
                img = np.array(Image.open(p).convert("RGB"))
                x   = val_tf(image=img)["image"].unsqueeze(0).to(DEVICE)
                f   = F.normalize(backbone(x), dim=-1)
                dists = torch.cdist(f, prototypes)
                pred  = dists.argmin(1).item()
                preds.append(pred)
                trues.append(true_label)

        f1 = f1_score(trues, preds, average="macro", zero_division=0)
        current_lr = optimizer.param_groups[0]['lr']

        if f1 > best_f1:
            best_f1    = f1
            best_preds = preds[:]
            no_improve = 0
        else:
            no_improve += 1

        avg_loss = total_loss / N_EPISODES
        avg_acc  = total_acc  / N_EPISODES
        print(f"    Epoch {epoch+1:>2}/{EPOCHS}  "
              f"lr={current_lr:.2e}  "
              f"ep_loss={avg_loss:.4f}  ep_acc={avg_acc:.3f}  "
              f"val F1={f1:.4f}  best={best_f1:.4f}")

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
        backbone = load_uni_backbone()

        tr_paths  = paths[tr_idx].tolist()
        tr_labels = labels_int[tr_idx].tolist()
        val_paths = paths[val_idx].tolist()
        val_labels = labels_int[val_idx].tolist()

        preds, best_f1 = train_one_fold(
            backbone, tr_paths, tr_labels, val_paths, val_labels
        )
        all_preds[val_idx] = preds
        ba = balanced_accuracy_score(labels_int[val_idx], preds)
        f1_scores.append(best_f1)
        ba_scores.append(ba)
        print(f"  Fold {fold+1} 结果: macro-F1={best_f1:.4f}  balanced-acc={ba:.4f}")

    print(f"\n=== 原型网络 CV 结果 ===")
    print(f"macro-F1:          {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"balanced-accuracy: {np.mean(ba_scores):.4f} ± {np.std(ba_scores):.4f}")
    print(f"对比 LoRA v8:      macro-F1 = 0.6934")

    print(f"\n=== 每类详细表现 ===")
    print(classification_report(labels_int, all_preds,
                                 target_names=CLASSES, zero_division=0))

if __name__ == "__main__":
    main()