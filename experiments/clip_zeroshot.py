import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, balanced_accuracy_score, classification_report
import open_clip
import warnings
warnings.filterwarnings("ignore")

TRAIN_DIR = "data/train_few_shot"
CLASSES   = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
SEED      = 42
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ── Prompt 设计 ────────────────────────────────────────────
# 由于类别匿名（Class_0~4），我们设计三套 prompt 策略对比：
#
# 策略A：通用医学描述（不含类别语义）
# 策略B：形态特征描述（基于肉眼观察到的视觉差异）
# 策略C：多模板集成（每类多个描述取平均）

PROMPTS_A = {
    "Class_0": ["a histology image of cell nucleus class 0",
                "a microscopy image of Class_0 nucleus"],
    "Class_1": ["a histology image of cell nucleus class 1",
                "a microscopy image of Class_1 nucleus"],
    "Class_2": ["a histology image of cell nucleus class 2",
                "a microscopy image of Class_2 nucleus"],
    "Class_3": ["a histology image of cell nucleus class 3",
                "a microscopy image of Class_3 nucleus"],
    "Class_4": ["a histology image of cell nucleus class 4",
                "a microscopy image of Class_4 nucleus"],
}

# 基于之前观察到的视觉特征设计
PROMPTS_B = {
    "Class_0": [
        "a histology image with dark purple background and dense tissue",
        "H&E stained image with deeply stained purple tissue, no distinct nucleus",
        "a microscopy image of densely packed dark stained cells",
    ],
    "Class_1": [
        "a histology image with light background and small dark nuclei",
        "H&E stained image showing small round dark blue nuclei on white background",
        "a microscopy image of small clearly defined cell nuclei in pairs",
    ],
    "Class_2": [
        "a histology image with pink background and large irregular dark nuclei",
        "H&E stained image showing large irregularly shaped nuclei on pink tissue",
        "a microscopy image of large dark stained nuclei with irregular shape",
    ],
    "Class_3": [
        "a histology image with light pink background and lightly stained nuclei",
        "H&E stained image showing lightly stained nuclei with varied morphology",
        "a microscopy image of nuclei with light chromatin and pale background",
    ],
    "Class_4": [
        "a histology image with light background and large round dark nuclei",
        "H&E stained image showing large round nuclei with clear nuclear membrane",
        "a microscopy image of large spherical nuclei with distinct borders",
    ],
}

# 混合通用医学模板
PROMPTS_C = {
    cls: [
        f"a pathology image of {cls} cell nucleus",
        f"H&E stained microscopy image of {cls}",
        f"a histological image showing {cls} nuclear morphology",
        f"a biomedical microscopy image of {cls}",
        f"a cell nucleus classified as {cls} in pathology",
    ]
    for cls in CLASSES
}

def load_train_data():
    paths, labels = [], []
    for cls in CLASSES:
        for fp in sorted(Path(TRAIN_DIR).glob(f"{cls}/*.png")) + \
                  sorted(Path(TRAIN_DIR).glob(f"{cls}/*.jpg")):
            paths.append(str(fp))
            labels.append(cls)
    print(f"训练集: {len(paths)} 张")
    return paths, labels

def load_clip():
    print("加载 CLIP ViT-L/14 ...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14",
        pretrained="C:/Users/lenovo/.cache/huggingface/hub/models--timm--vit_large_patch14_clip_224.openai/snapshots/main/open_clip_model.safetensors"
    )
    tokenizer = open_clip.get_tokenizer("ViT-L-14")
    model = model.to(DEVICE).eval()
    return model, preprocess, tokenizer

@torch.no_grad()
def build_text_features(model, tokenizer, prompts_dict):
    """为每个类别构建文本特征（多模板平均）"""
    text_feats = []
    for cls in CLASSES:
        prompts = prompts_dict[cls]
        tokens  = tokenizer(prompts).to(DEVICE)
        feats   = model.encode_text(tokens)           # (P, D)
        feats   = F.normalize(feats, dim=-1)
        avg     = feats.mean(0)
        text_feats.append(F.normalize(avg, dim=-1))
    return torch.stack(text_feats)                    # (5, D)

@torch.no_grad()
def zero_shot_predict(model, preprocess, text_feats, paths, temperature=50.0):
    """对图像列表做 zero-shot 预测，返回概率矩阵 (N, 5)"""
    all_probs = []
    for p in tqdm(paths, desc="CLIP zero-shot"):
        img    = preprocess(Image.open(p).convert("RGB")).unsqueeze(0).to(DEVICE)
        feat   = F.normalize(model.encode_image(img), dim=-1)
        logits = feat @ text_feats.T * temperature
        probs  = F.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs[0])
    return np.array(all_probs)  # (N, 5)

def evaluate_prompts(name, prompts_dict, model, preprocess, tokenizer,
                     paths, labels_int):
    """评估一套 prompt 策略"""
    print(f"\n{'='*50}")
    print(f"Prompt 策略: {name}")
    print(f"{'='*50}")

    text_feats = build_text_features(model, tokenizer, prompts_dict)
    probs      = zero_shot_predict(model, preprocess, text_feats, paths)
    preds      = probs.argmax(1)

    f1 = f1_score(labels_int, preds, average="macro", zero_division=0)
    ba = balanced_accuracy_score(labels_int, preds)

    print(f"macro-F1:          {f1:.4f}")
    print(f"balanced-accuracy: {ba:.4f}")
    print(classification_report(labels_int, preds,
                                  target_names=CLASSES, zero_division=0))
    return f1, ba

def few_shot_linear_probe(model, preprocess, paths, labels_int):
    """
    CLIP few-shot linear probe：
    用训练集50张/类作为 support set，训练线性分类头
    5折CV评估
    """
    print(f"\n{'='*50}")
    print(f"CLIP Few-shot Linear Probe（训练集作为 support set）")
    print(f"{'='*50}")

    # 提取 CLIP 图像特征
    feats = []
    for p in tqdm(paths, desc="提取CLIP特征"):
        img  = preprocess(Image.open(p).convert("RGB")).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            feat = F.normalize(model.encode_image(img), dim=-1)
        feats.append(feat.squeeze(0).cpu().numpy())
    feats = np.array(feats)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    clf = LogisticRegression(
        C=50.0, max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        multi_class="multinomial",
        random_state=SEED,
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_val_score(clf, feats, labels_int,
                              cv=skf, scoring="f1_macro", n_jobs=-1)
    print(f"5折 CV macro-F1: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores.mean()

def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    model, preprocess, tokenizer = load_clip()

    # ── 三套 zero-shot prompt 策略对比 ────────────────────
    results = {}
    for name, prompts in [("A_通用匿名描述", PROMPTS_A),
                           ("B_形态特征描述", PROMPTS_B),
                           ("C_混合医学模板", PROMPTS_C)]:
        f1, ba = evaluate_prompts(name, prompts, model, preprocess,
                                   tokenizer, paths, labels_int)
        results[name] = (f1, ba)

    # ── Few-shot linear probe ──────────────────────────────
    fs_f1 = few_shot_linear_probe(model, preprocess, paths, labels_int)
    results["D_Few-shot_LinearProbe"] = (fs_f1, None)

    # ── 汇总 ──────────────────────────────────────────────
    print(f"\n{'='*50}")
    print(f"CLIP 实验汇总")
    print(f"{'='*50}")
    print(f"{'方法':30}  {'macro-F1':>10}  {'bal-acc':>10}")
    print("-" * 55)
    for name, (f1, ba) in results.items():
        ba_str = f"{ba:.4f}" if ba is not None else "  -   "
        print(f"{name:30}  {f1:>10.4f}  {ba_str:>10}")
    print(f"\n对比 UNI+LoRA v8:               0.6934")
    print(f"\n结论：CLIP zero-shot 效果有限，原因是类别匿名无语义信息，")
    print(f"      语言模型无法从 Class_X 这样的标签推断视觉特征。")
    print(f"      形态特征描述（策略B）依赖人工观察，泛化性差。")
    print(f"      最终选择 UNI+LoRA 作为主方案。")

if __name__ == "__main__":
    main()