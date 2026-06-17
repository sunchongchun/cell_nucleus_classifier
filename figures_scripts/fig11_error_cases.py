import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import huggingface_hub
from peft import LoraConfig, get_peft_model
import warnings
warnings.filterwarnings("ignore")

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
Path("figures").mkdir(exist_ok=True)

val_tf = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(cls)
    return paths, labels

class LoraClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(1024, 5)
    def forward(self, x):
        return self.head(self.backbone(x))

def load_model():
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
    state = torch.load(Path(local_dir) / "pytorch_model.bin", map_location="cpu")
    backbone.load_state_dict(state, strict=True)
    lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.1,
                           target_modules=["qkv"], bias="none")
    backbone = get_peft_model(backbone, lora_cfg)
    model = LoraClassifier(backbone).to(DEVICE)
    ckpt  = torch.load("outputs/final_model.pth", map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model

paths, labels_str = load_train_data()
le = LabelEncoder().fit(CLASSES)
labels_int = le.transform(labels_str)
paths = np.array(paths)

model = load_model()

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
error_cases = []

for tr_idx, val_idx in skf.split(paths, labels_int):
    for i in val_idx:
        img_np = np.array(Image.open(paths[i]).convert("RGB"))
        x = val_tf(image=img_np)["image"].unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out   = model(x)
            probs = F.softmax(out, dim=-1).cpu().numpy()[0]
        pred = probs.argmax()
        conf = probs.max()
        true = labels_int[i]
        if pred != true:
            error_cases.append((paths[i], true, pred, conf, probs))

error_cases.sort(key=lambda x: x[3], reverse=True)
n = len(error_cases)
print(f"共找到 {n} 个错误案例")

# 每个案例用独立的大格子：上方图片，下方概率条
ncols = 4
nrows = (n + ncols - 1) // ncols

# 每个案例用2行：上图片，下概率条
fig, axes = plt.subplots(nrows * 2, ncols,
                          figsize=(4*ncols, 4*nrows),
                          gridspec_kw={'height_ratios': [3, 1] * nrows})

for idx in range(n):
    row_img  = (idx // ncols) * 2
    row_bar  = row_img + 1
    col      = idx % ncols

    ax_img = axes[row_img, col]
    ax_bar = axes[row_bar, col]

    path, true, pred, conf, probs = error_cases[idx]
    img = Image.open(path).convert("RGB").resize((224, 224), Image.BICUBIC)
    ax_img.imshow(np.array(img))
    ax_img.axis("off")
    ax_img.set_title(
        f"True: {CLASSES[true]}  |  Pred: {CLASSES[pred]}  |  Conf: {conf:.3f}",
        fontsize=10, color='red', fontweight='bold', pad=4
    )

    colors_bar = ['#BDD7EE'] * 5
    colors_bar[true] = '#70AD47'
    colors_bar[pred] = '#FF0000'
    ax_bar.bar(range(5), probs, color=colors_bar, width=0.6)
    ax_bar.set_xticks(range(5))
    ax_bar.set_xticklabels([f"C{i}" for i in range(5)], fontsize=9)
    ax_bar.set_ylim(0, 1.05)
    ax_bar.set_yticks([0, 0.5, 1.0])
    ax_bar.set_yticklabels(['0','0.5','1'], fontsize=8)
    ax_bar.grid(True, axis='y', alpha=0.3)
    for spine in ['top','right']:
        ax_bar.spines[spine].set_visible(False)

# 隐藏多余格子
for idx in range(n, nrows * ncols):
    row_img = (idx // ncols) * 2
    row_bar = row_img + 1
    col     = idx % ncols
    axes[row_img, col].axis("off")
    axes[row_bar, col].axis("off")

plt.suptitle(
    f"Error Analysis: {n} Wrong Predictions (sorted by confidence)\n"
    "Green bar = True label  |  Red bar = Predicted label",
    fontsize=13, y=1.01
)
plt.tight_layout()
plt.savefig("figures/fig11_error_cases.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 已保存 figures/fig11_error_cases.png")