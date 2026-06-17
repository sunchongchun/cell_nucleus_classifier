import torch
import torch.nn as nn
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
def extract_clip_features(model, preprocess, paths):
    """提取 CLIP 图像特征"""
    feats = []
    for p in tqdm(paths, desc="提取CLIP特征"):
        img  = preprocess(Image.open(p).convert("RGB")).unsqueeze(0).to(DEVICE)
        feat = F.normalize(model.encode_image(img), dim=-1)
        feats.append(feat.squeeze(0).cpu().numpy())
    return np.array(feats)

# ══════════════════════════════════════════════════════════
# 方法1：kNN 最近邻分类
# ══════════════════════════════════════════════════════════
def knn_predict(support_feats, support_labels, query_feats, k=5, temperature=0.07):
    """
    余弦相似度 kNN：
    找最近的 k 个训练样本，用温度 softmax 加权投票
    temperature 越小越尖锐
    """
    n_classes = len(CLASSES)
    sim = query_feats @ support_feats.T      # (N_query, N_support)

    topk = min(k, support_feats.shape[0])
    topk_idx = np.argsort(-sim, axis=1)[:, :topk]
    topk_sim  = np.take_along_axis(sim, topk_idx, axis=1)

    # 温度 softmax 加权
    weights = np.exp(topk_sim / temperature)
    weights = weights / weights.sum(1, keepdims=True)

    probs = np.zeros((len(query_feats), n_classes))
    for i in range(len(query_feats)):
        for j_local, j_global in enumerate(topk_idx[i]):
            probs[i, support_labels[j_global]] += weights[i, j_local]
    return probs

def eval_knn(feats, labels_int, k_values=[1, 3, 5, 7, 9]):
    """在不同 k 值下评估 kNN"""
    print(f"\n{'='*50}")
    print(f"方法1：CLIP kNN 最近邻分类")
    print(f"{'='*50}")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    best_k, best_score = 1, -1
    print(f"{'k':>5}  {'macro-F1':>10}  {'std':>8}")
    print("-" * 30)

    for k in k_values:
        fold_scores = []
        for tr_idx, val_idx in skf.split(feats, labels_int):
            probs = knn_predict(feats[tr_idx], labels_int[tr_idx],
                                 feats[val_idx], k=k)
            preds = probs.argmax(1)
            fold_scores.append(f1_score(labels_int[val_idx], preds,
                                         average="macro", zero_division=0))
        avg = np.mean(fold_scores)
        print(f"{k:>5}  {avg:>10.4f}  {np.std(fold_scores):>8.4f}")
        if avg > best_score:
            best_score, best_k = avg, k

    print(f"\n最优 k={best_k}，macro-F1={best_score:.4f}")
    return best_k, best_score

# ══════════════════════════════════════════════════════════
# 方法2：Prompt Tuning（可学习文本向量）
# ══════════════════════════════════════════════════════════
class LearnablePrompt(nn.Module):
    """
    为每个类别学习一个可优化的文本 embedding 向量
    不依赖任何文字描述，纯粹从图像特征中学习
    相当于让模型自动找到每类的最优文本锚点
    """
    def __init__(self, clip_model, n_classes=5, embed_dim=768):
        super().__init__()
        self.clip_model = clip_model
        # 每个类别一个可学习的 prompt 向量（初始化为随机）
        self.prompts = nn.Parameter(
            torch.randn(n_classes, embed_dim) * 0.02
        )

    def forward(self, img_feats):
        """
        img_feats: (B, D) 已归一化的图像特征
        返回: (B, n_classes) logits
        """
        # 归一化 prompt 向量
        prompt_feats = F.normalize(self.prompts, dim=-1)  # (5, D)
        logits = img_feats @ prompt_feats.T * 100.0        # (B, 5)
        return logits

def train_prompt_tuning(clip_feats, labels_int, tr_idx, val_idx,
                         embed_dim=768, epochs=200, lr=1e-2):
    """
    在训练折上优化 prompt 向量，在验证折上评估
    """
    tr_feats  = torch.tensor(clip_feats[tr_idx], dtype=torch.float32).to(DEVICE)
    tr_labels = torch.tensor(labels_int[tr_idx]).to(DEVICE)
    val_feats = torch.tensor(clip_feats[val_idx], dtype=torch.float32).to(DEVICE)

    # 冻结 CLIP，只训练 prompt 向量
    prompt_model = LearnablePrompt(
        clip_model=None, n_classes=5, embed_dim=embed_dim
    ).to(DEVICE)

    # 类别权重
    weights = torch.tensor([1.0, 1.0, 1.5, 1.2, 1.2]).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW([prompt_model.prompts], lr=lr,
                                   weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    best_f1, best_preds, no_improve = -1, None, 0
    patience = 30

    for epoch in range(epochs):
        prompt_model.train()
        optimizer.zero_grad()
        logits = prompt_model(tr_feats)
        loss   = criterion(logits, tr_labels)
        loss.backward()
        optimizer.step()
        scheduler.step()

        prompt_model.eval()
        with torch.no_grad():
            val_logits = prompt_model(val_feats)
            preds = val_logits.argmax(1).cpu().numpy()

        f1 = f1_score(labels_int[val_idx], preds,
                       average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1    = f1
            best_preds = preds.tolist()
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    return best_preds, best_f1

def eval_prompt_tuning(feats, labels_int):
    """5折CV评估 Prompt Tuning"""
    print(f"\n{'='*50}")
    print(f"方法2：CLIP Prompt Tuning（可学习文本向量）")
    print(f"{'='*50}")

    embed_dim = feats.shape[1]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    all_preds = np.zeros(len(labels_int), dtype=int)
    f1_scores, ba_scores = [], []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(feats, labels_int)):
        preds, best_f1 = train_prompt_tuning(
            feats, labels_int, tr_idx, val_idx, embed_dim=embed_dim
        )
        all_preds[val_idx] = preds
        ba = balanced_accuracy_score(labels_int[val_idx], preds)
        f1_scores.append(best_f1)
        ba_scores.append(ba)
        print(f"  Fold {fold+1}: macro-F1={best_f1:.4f}  balanced-acc={ba:.4f}")

    print(f"\nmacro-F1:          {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"balanced-accuracy: {np.mean(ba_scores):.4f} ± {np.std(ba_scores):.4f}")
    print(f"\n=== 每类详细表现 ===")
    print(classification_report(labels_int, all_preds,
                                  target_names=CLASSES, zero_division=0))
    return np.mean(f1_scores)

# ══════════════════════════════════════════════════════════
# 方法3：原型分类（每类取平均特征作为原型）
# ══════════════════════════════════════════════════════════
def eval_prototype(feats, labels_int):
    """
    原型分类：
    用训练折中每类的平均特征作为原型
    测试时找最近原型
    这是 few-shot 最纯粹的形式
    """
    print(f"\n{'='*50}")
    print(f"方法3：CLIP 原型分类（每类均值特征）")
    print(f"{'='*50}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    all_preds = np.zeros(len(labels_int), dtype=int)
    f1_scores, ba_scores = [], []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(feats, labels_int)):
        # 计算每类原型
        prototypes = []
        for c in range(len(CLASSES)):
            cls_feats = feats[tr_idx][labels_int[tr_idx] == c]
            proto = cls_feats.mean(0)
            prototypes.append(proto / np.linalg.norm(proto))
        prototypes = np.array(prototypes)  # (5, D)

        # 余弦相似度预测
        sim   = feats[val_idx] @ prototypes.T  # (N_val, 5)
        preds = sim.argmax(1)
        all_preds[val_idx] = preds

        f1 = f1_score(labels_int[val_idx], preds,
                       average="macro", zero_division=0)
        ba = balanced_accuracy_score(labels_int[val_idx], preds)
        f1_scores.append(f1)
        ba_scores.append(ba)
        print(f"  Fold {fold+1}: macro-F1={f1:.4f}  balanced-acc={ba:.4f}")

    print(f"\nmacro-F1:          {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    print(f"balanced-accuracy: {np.mean(ba_scores):.4f} ± {np.std(ba_scores):.4f}")
    return np.mean(f1_scores)

# ══════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════
def main():
    paths, labels_str = load_train_data()
    le = LabelEncoder().fit(CLASSES)
    labels_int = le.transform(labels_str)

    model, preprocess, tokenizer = load_clip()

    # 提取一次特征，所有方法共用
    print("\n提取 CLIP 图像特征...")
    feats = extract_clip_features(model, preprocess, paths)
    print(f"特征维度: {feats.shape}")

    # 方法1：kNN
    best_k, knn_score = eval_knn(feats, labels_int)

    # 方法2：Prompt Tuning
    pt_score = eval_prompt_tuning(feats, labels_int)

    # 方法3：原型分类
    proto_score = eval_prototype(feats, labels_int)

    # 汇总
    print(f"\n{'='*55}")
    print(f"CLIP Few-shot 方法汇总")
    print(f"{'='*55}")
    print(f"{'方法':35}  {'macro-F1':>10}")
    print("-" * 50)
    print(f"{'kNN (k=' + str(best_k) + ')':35}  {knn_score:>10.4f}")
    print(f"{'Prompt Tuning（可学习向量）':35}  {pt_score:>10.4f}")
    print(f"{'原型分类':35}  {proto_score:>10.4f}")
    print(f"{'Zero-shot（最好的C策略）':35}  {'0.1006':>10}")
    print(f"{'Linear Probe（之前结果）':35}  {'0.4314':>10}")
    print(f"\n对比 UNI+LoRA v8:               0.6934")

if __name__ == "__main__":
    main()