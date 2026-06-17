# train_final.py
# 用全量250张训练最终模型，保存权重供预测使用
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, classification_report
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import huggingface_hub
from peft import LoraConfig, get_peft_model
import warnings
warnings.filterwarnings("ignore")

TRAIN_DIR     = "data/train_few_shot"
SAVE_PATH     = "outputs/final_model.pth"   # 权重保存路径
CLASSES       = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED          = 42
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# v8 最优配置
LORA_R        = 16
LORA_ALPHA    = 32
LORA_DROPOUT  = 0.1
EPOCHS        = 60     # 全量训练不需要太多轮，根据之前CV峰值在50~70轮
LR            = 1e-4
WARMUP_EPOCHS = 5
BATCH_SIZE    = 16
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
    print(f"训练集: {len(paths)} 张（全量）")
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
    Path("outputs").mkdir(exist_ok=True)

    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    ds     = CellDataset(paths, labels_int.tolist(), train_tf)
    loader = DataLoader(ds, batch_size=BATCH_SIZE,
                         shuffle=True, num_workers=0)

    backbone = load_uni_lora()
    model    = LoraClassifier(backbone).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(),
                                   lr=LR, weight_decay=0.01)
    scheduler = get_scheduler_with_warmup(optimizer, WARMUP_EPOCHS, EPOCHS)

    print(f"\n开始训练，共 {EPOCHS} 轮 ...")
    print(f"{'Epoch':>6}  {'lr':>8}  {'loss':>8}  {'train F1':>10}")
    print("-" * 40)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []

        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
        scheduler.step()

        avg_loss   = total_loss / len(loader)
        train_f1   = f1_score(all_labels, all_preds,
                               average="macro", zero_division=0)
        current_lr = optimizer.param_groups[0]['lr']

        if (epoch + 1) % 10 == 0:
            print(f"{epoch+1:>6}  {current_lr:>8.2e}  "
                  f"{avg_loss:>8.4f}  {train_f1:>10.4f}")

    # 保存模型权重和标签编码器
    torch.save({
        "model_state_dict": model.state_dict(),
        "lora_config": {
            "r": LORA_R, "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT,
        },
        "classes": CLASSES,
        "epochs_trained": EPOCHS,
    }, SAVE_PATH)

    print(f"\n✓ 模型已保存到 {SAVE_PATH}")
    print(f"最终训练集 macro-F1: {train_f1:.4f}（有泄漏，仅供参考）")
    print(classification_report(all_labels, all_preds,
                                  target_names=CLASSES, zero_division=0))

if __name__ == "__main__":
    main()