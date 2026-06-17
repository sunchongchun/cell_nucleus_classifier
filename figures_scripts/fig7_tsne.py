import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from sklearn.manifold import TSNE
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
import huggingface_hub
from peft import LoraConfig, get_peft_model
import torch.nn as nn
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
    print("加载模型...")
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

model = load_model()

# 提取特征（微调前：用原始UNI权重）
print("提取微调后特征...")
feats_finetuned = []
with torch.no_grad():
    for p in paths:
        img = np.array(Image.open(p).convert("RGB"))
        x   = val_tf(image=img)["image"].unsqueeze(0).to(DEVICE)
        f   = F.normalize(model.backbone(x), dim=-1)
        feats_finetuned.append(f.squeeze(0).cpu().numpy())
feats_finetuned = np.array(feats_finetuned)

# 提取原始UNI特征（未微调）
print("提取原始UNI特征...")
local_dir = huggingface_hub.snapshot_download(
    repo_id="MahmoodLab/uni",
    cache_dir="model_cache",
    token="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",
)
uni_orig = timm.create_model(
    "vit_large_patch16_224",
    img_size=224, patch_size=16,
    init_values=1e-5, num_classes=0,
    dynamic_img_size=True,
)
state = torch.load(Path(local_dir) / "pytorch_model.bin", map_location="cpu")
uni_orig.load_state_dict(state, strict=True)
uni_orig = uni_orig.to(DEVICE).eval()

feats_original = []
with torch.no_grad():
    for p in paths:
        img = np.array(Image.open(p).convert("RGB"))
        x   = val_tf(image=img)["image"].unsqueeze(0).to(DEVICE)
        f   = F.normalize(uni_orig(x), dim=-1)
        feats_original.append(f.squeeze(0).cpu().numpy())
feats_original = np.array(feats_original)

# t-SNE
print("运行 t-SNE...")
colors  = ['#2E75B6','#ED7D31','#A9D18E','#C00000','#7030A0']
markers = ['o', 's', '^', 'D', 'P']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, feats, title in zip(
    axes,
    [feats_original, feats_finetuned],
    ["UNI (Original, No Fine-tuning)", "UNI + LoRA v8 (Fine-tuned)"]
):
    tsne = TSNE(n_components=2, random_state=42, perplexity=20, max_iter=1000)
    feats2 = tsne.fit_transform(feats)

    for i, cls in enumerate(CLASSES):
        mask = labels_int == i
        ax.scatter(feats2[mask, 0], feats2[mask, 1],
                    c=colors[i], marker=markers[i],
                    label=cls, s=80, alpha=0.85,
                    edgecolors='white', linewidths=0.5)
    ax.legend(fontsize=10, loc='best')
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("t-SNE 1", fontsize=11)
    ax.set_ylabel("t-SNE 2", fontsize=11)
    ax.grid(True, alpha=0.3)

plt.suptitle("t-SNE Feature Visualization (Training Set, 250 samples)",
              fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig("figures/fig7_tsne.png", dpi=150, bbox_inches="tight")
plt.close()
print("✓ 已保存 figures/fig7_tsne.png")