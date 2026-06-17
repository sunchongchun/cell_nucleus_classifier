# 细胞核分类挑战赛

机器学习课程期末大作业：在每类仅有 50 张训练样本的条件下，构建 5 分类细胞核图像分类器。

- **CV macro-F1（5折交叉验证估计）**：0.6934
- **Test macro-F1（最终测试集）**：0.5097
- **Test Balanced Accuracy**：0.6221

---

## 项目结构

```
cell_nucleus_classifier/
├── train_final.py              # 最终训练脚本（全量250张，保存模型权重）
├── predict.py                  # 普通预测脚本（生成submission.csv）
├── predict_best.py             # TTA+温度缩放预测脚本（最终提交版本）
├── submission.csv              # 最终提交文件
├── README.md
├── .gitignore
│
├── experiments/                # 所有实验脚本（按探索顺序排列）
│   │
│   ├── # ── 阶段一：特征提取 + 分类头 ──────────────────────
│   ├── baseline.py             # DINOv2 ViT-S + LogReg C=1（基线）
│   ├── baseline_vitb.py        # DINOv2 ViT-B 对比实验
│   ├── baseline_search_c.py    # DINOv2 ViT-S + 搜索最优C值
│   ├── dino_aug.py             # DINOv2 + 数据增强×30
│   ├── dino_aug_v2.py          # DINOv2 + 数据增强（改进版）
│   ├── dino_svm.py             # DINOv2 + SVM
│   ├── dino_tta.py             # DINOv2 + TTA（8种变换）
│   ├── clip_probe.py           # CLIP ViT-L/14 + LogReg
│   ├── uni_probe.py            # UNI + LogReg（固定特征）
│   ├── uni_search_c.py         # UNI + 搜索最优C值
│   ├── uni_svm.py              # UNI + SVM
│   ├── uni_analysis.py         # UNI 特征详细分析（混淆矩阵）
│   ├── uni_multilayer.py       # UNI 多尺度特征融合（6/12/18/24层）
│   │
│   ├── # ── 阶段二：UNI + LoRA 微调 ─────────────────────────
│   ├── uni_lora.py             # LoRA v1：r=8，30轮基础版
│   ├── uni_lora_v2.py          # LoRA v2：r=8，80轮+早停
│   ├── uni_lora_v3.py          # LoRA v3：r=16（最优秩）
│   ├── uni_lora_v4.py          # LoRA v4：r=32
│   ├── uni_lora_v5.py          # LoRA v5：弱颜色增强+Label Smoothing
│   ├── uni_lora_v6.py          # LoRA v6：Mixup数据增强
│   ├── uni_lora_v7.py          # LoRA v7：Warmup 10轮
│   ├── uni_lora_v8.py          # LoRA v8：Warmup 5轮+类别权重 ★最优
│   ├── uni_lora_v9.py          # LoRA v9：Focal Loss
│   ├── uni_lora_v10.py         # LoRA v10：128×128超分辨率
│   ├── uni_lora_v11.py         # LoRA v11：DoRA
│   ├── uni_lora_v12.py         # LoRA v12：增强正则化
│   │
│   ├── # ── 阶段三：其他方向探索 ─────────────────────────────
│   ├── clip_zeroshot.py        # CLIP Zero-shot（3套Prompt策略）
│   ├── clip_fewshot.py         # CLIP Few-shot（kNN/原型/Prompt Tuning）
│   ├── clip_uni_concat.py      # CLIP+UNI双特征拼接
│   ├── uni_supcon.py           # 监督对比学习（SupCon两阶段）
│   ├── proto_net.py            # 原型网络
│   ├── preprocess_upsample.py  # 超分辨率预处理（双三次插值+锐化）
│   ├── visualize_samples.py    # 训练集样本可视化
│   │
│   └── # ── 诊断工具 ─────────────────────────────────────────
│       ├── diagnose.py         # 过拟合诊断（训练曲线记录）
│       └── check_overfit.py    # 过拟合检验
│
├── figures_scripts/            # 报告图表生成脚本
│   ├── fig0_architecture.py    # 模型架构图
│   ├── fig1_distribution.py    # 数据集分布图
│   ├── fig2_samples_v2.py      # 训练集样本展示
│   ├── fig3_augmentation.py    # 数据增强效果
│   ├── fig4_training_curve.py  # 训练曲线+Gap图
│   ├── fig5_confusion_matrix.py # 混淆矩阵
│   ├── fig6_comparison.py      # 所有方法对比
│   ├── fig7_tsne.py            # t-SNE特征可视化
│   ├── fig8_radar.py           # 每类指标柱状图+雷达图
│   ├── fig9_clip_comparison.py # CLIP方法对比
│   ├── fig10_ablation.py       # 消融实验
│   └── fig11_error_cases.py    # 错误案例分析
│
├── figures/                    # 生成的图表（运行figures_scripts后产生）
├── data/                       # 数据集（不含，需自行下载）
│   ├── train_few_shot/         # 训练集（250张，Class_0~4各50张）
│   └── test/test_shuffled/     # 测试集（61,881张）
└── outputs/                    # 模型权重（不含，运行train_final.py后产生）
    └── final_model.pth         # 最终训练模型
```

---

## 环境配置

### 硬件要求

- GPU 显存 ≥ 8GB（开发环境：NVIDIA RTX 4060 Laptop 8GB）
- CUDA 12.x

### 安装步骤

```bash
# 1. 创建conda环境
conda create -n cell_clf python=3.10
conda activate cell_clf

# 2. 安装PyTorch（CUDA 12.x）
pip install torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. 安装核心依赖
pip install timm peft huggingface_hub
pip install open-clip-torch
pip install albumentations scikit-learn
pip install pandas tqdm matplotlib seaborn
```

### 预训练模型下载

本项目使用 UNI 病理基础模型，需要先申请访问权限：

1. 访问 https://huggingface.co/MahmoodLab/uni
2. 申请模型访问权限（需填写使用说明）
3. 获取 HuggingFace Token 后替换代码中的 token 字段

CLIP ViT-L/14 模型通过 open_clip 自动下载，无需额外申请。

---

## 数据准备

```
data/
├── train_few_shot/
│   ├── Class_0/    # 50张
│   ├── Class_1/    # 50张
│   ├── Class_2/    # 50张
│   ├── Class_3/    # 50张
│   └── Class_4/    # 50张
└── test/
    └── test_shuffled/   # 61,881张，格式：test_00001.png
```

---

## 复现步骤

### 步骤1：训练最终模型

```bash
python train_final.py
```

使用全量 250 张训练集，UNI + LoRA v8 配置，训练 60 轮，模型保存至 `outputs/final_model.pth`。

预计训练时间：约 15 分钟（RTX 4060 Laptop）

### 步骤2：生成预测结果

```bash
# 方法1：普通预测（约 40 分钟）
python predict.py

# 方法2：TTA + 温度缩放（约 5~6 小时，最终提交版本）
python predict_best.py
```

输出文件：`submission.csv`

格式：
```
filename,label
test_00001.png,Class_3
test_00002.png,Class_0
...
```

### 步骤3：复现5折交叉验证实验

```bash
# 最优方案 UNI + LoRA v8（CV macro-F1=0.6934）
python experiments/uni_lora_v8.py

# CLIP zero-shot（3套Prompt策略）
python experiments/clip_zeroshot.py

# CLIP few-shot（kNN/原型/Prompt Tuning）
python experiments/clip_fewshot.py

# 监督对比学习
python experiments/uni_supcon.py
```

### 步骤4：生成报告图表

```bash
cd figures_scripts

python fig0_architecture.py   # 模型架构图
python fig1_distribution.py   # 数据集分布
python fig2_samples_v2.py     # 样本展示
python fig3_augmentation.py   # 数据增强效果
python fig4_training_curve.py # 训练曲线
python fig5_confusion_matrix.py # 混淆矩阵
python fig6_comparison.py     # 方法对比
python fig7_tsne.py           # t-SNE可视化（需加载模型，较慢）
python fig8_radar.py          # 每类指标
python fig9_clip_comparison.py # CLIP对比
python fig10_ablation.py      # 消融实验
python fig11_error_cases.py   # 错误案例（需加载模型，较慢）
```

图表保存至 `figures/` 目录。

---

## 实验结果汇总

| 实验 | 关键配置 | CV macro-F1 | Balanced Acc |
|------|----------|-------------|--------------|
| **LoRA v8（最终）** | r=16, Warmup5, 类别权重 | **0.6934** | **0.6960** |
| LoRA v7 | r=16, Warmup10 | 0.6795 | 0.6800 |
| DoRA v11 | use_dora=True | 0.6754 | 0.6760 |
| LoRA v3 | r=16 基础版 | 0.6695 | 0.6680 |
| LoRA v9 | Focal Loss | 0.6505 | 0.6520 |
| LoRA v2 | r=8, 80轮 | 0.6458 | 0.6440 |
| SupCon两阶段 | 对比学习+线性头 | 0.5208 | 0.5200 |
| UNI + LogReg | C=50, 固定特征 | 0.5406 | 0.5400 |
| DINOv2 + LogReg | C=10 | 0.5229 | — |
| CLIP Prompt Tuning | 可学习文本向量 | 0.4460 | 0.4560 |
| CLIP Zero-shot | 混合医学模板 | 0.1006 | 0.2040 |

**测试集最终成绩：macro-F1 = 0.5097，Balanced Accuracy = 0.6221**

---

## 预训练模型说明

| 模型 | 来源 | 参数量 | 许可证 |
|------|------|--------|--------|
| UNI (ViT-L) | MahmoodLab/HuggingFace | 307M | CC BY-NC 4.0 |
| CLIP ViT-L/14 | OpenAI/open_clip | 307M | MIT |
| DINOv2 ViT-S/14 | Meta/HuggingFace | 21M | Apache 2.0 |
| DINOv2 ViT-B/14 | Meta/HuggingFace | 86M | Apache 2.0 |

---

## 参考文献

1. Chen et al., *Towards a General-Purpose Foundation Model for Computational Pathology*, Nature Medicine, 2024. https://www.nature.com/articles/s41591-024-02857-3

2. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022. https://openreview.net/forum?id=nZeVKeeFYf9

3. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021. https://proceedings.mlr.press/v139/radford21a.html

4. Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2023. https://arxiv.org/abs/2304.07193

5. Khosla et al., *Supervised Contrastive Learning*, NeurIPS 2020. https://proceedings.neurips.cc/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html
