import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

matplotlib.rcParams['font.family'] = 'DejaVu Sans'
Path("figures").mkdir(exist_ok=True)

fig, ax = plt.subplots(1, 1, figsize=(16, 8))
ax.set_xlim(0, 16)
ax.set_ylim(0, 8)
ax.axis('off')
fig.patch.set_facecolor('white')

def draw_box(ax, x, y, w, h, color, label, sublabel=None, fontsize=11):
    box = FancyBboxPatch((x, y), w, h,
                          boxstyle="round,pad=0.1",
                          facecolor=color, edgecolor='#333333',
                          linewidth=1.5, zorder=3)
    ax.add_patch(box)
    if sublabel:
        ax.text(x + w/2, y + h/2 + 0.18, label,
                ha='center', va='center', fontsize=fontsize,
                fontweight='bold', zorder=4)
        ax.text(x + w/2, y + h/2 - 0.25, sublabel,
                ha='center', va='center', fontsize=8.5,
                color='#444444', zorder=4)
    else:
        ax.text(x + w/2, y + h/2, label,
                ha='center', va='center', fontsize=fontsize,
                fontweight='bold', zorder=4)

def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#333333',
                                lw=2.0), zorder=5)

# ── 输入图像 ──────────────────────────────────────────────
draw_box(ax, 0.3, 2.8, 1.6, 2.4, '#E8F4FD', 'Input\nImage',
          '32×32 RGB', fontsize=10)

draw_arrow(ax, 1.9, 4.0, 2.4, 4.0)

# ── 上采样 ────────────────────────────────────────────────
draw_box(ax, 2.4, 3.2, 1.5, 1.6, '#FFF3E0', 'Resize',
          '224×224', fontsize=10)

draw_arrow(ax, 3.9, 4.0, 4.4, 4.0)

# ── Patch Embedding ───────────────────────────────────────
draw_box(ax, 4.4, 3.2, 1.5, 1.6, '#F3E5F5', 'Patch\nEmbed',
          '196 tokens', fontsize=10)

draw_arrow(ax, 5.9, 4.0, 6.3, 4.0)

# ── UNI ViT-L Backbone（大框）────────────────────────────
backbone_box = FancyBboxPatch((6.3, 1.2), 5.2, 5.6,
                               boxstyle="round,pad=0.15",
                               facecolor='#E8F5E9',
                               edgecolor='#2E7D32',
                               linewidth=2.5, zorder=2)
ax.add_patch(backbone_box)
ax.text(8.9, 6.55, 'UNI ViT-L Backbone (Frozen)',
        ha='center', va='center', fontsize=11,
        fontweight='bold', color='#2E7D32', zorder=4)
ax.text(8.9, 6.15, '307M parameters  |  CC BY-NC 4.0',
        ha='center', va='center', fontsize=8.5,
        color='#555555', zorder=4)

# ── Transformer Blocks ────────────────────────────────────
for i, (label, color) in enumerate([
    ('Transformer\nBlock 1-8', '#C8E6C9'),
    ('Transformer\nBlock 9-16', '#C8E6C9'),
    ('Transformer\nBlock 17-24', '#C8E6C9'),
]):
    bx = 6.55 + i * 1.6
    draw_box(ax, bx, 2.0, 1.35, 1.5, color, label, fontsize=8)

    # LoRA 标注
    lora_box = FancyBboxPatch((bx + 0.1, 3.65), 1.15, 0.55,
                               boxstyle="round,pad=0.05",
                               facecolor='#FF8A65',
                               edgecolor='#E64A19',
                               linewidth=1.5, zorder=5)
    ax.add_patch(lora_box)
    ax.text(bx + 0.675, 3.925, 'LoRA\nr=16',
            ha='center', va='center', fontsize=7.5,
            fontweight='bold', color='white', zorder=6)

# ── 块间箭头 ──────────────────────────────────────────────
draw_arrow(ax, 7.9, 2.75, 8.15, 2.75)
draw_arrow(ax, 9.5, 2.75, 9.75, 2.75)

# ── CLS Token ─────────────────────────────────────────────
draw_box(ax, 7.2, 4.55, 3.4, 1.0, '#FFF9C4',
          '[CLS] Token  →  1024-dim Feature', fontsize=9)

# ── backbone 到 CLS 箭头 ──────────────────────────────────
ax.annotate('', xy=(8.9, 4.55), xytext=(8.9, 3.5),
            arrowprops=dict(arrowstyle='->', color='#333333', lw=1.5), zorder=5)

draw_arrow(ax, 11.5, 4.0, 12.0, 4.0)

# ── 分类头 ────────────────────────────────────────────────
draw_box(ax, 12.0, 3.2, 1.6, 1.6, '#E3F2FD',
          'Linear\nHead', '1024→5', fontsize=10)

draw_arrow(ax, 13.6, 4.0, 14.1, 4.0)

# ── 输出 ──────────────────────────────────────────────────
output_colors = ['#2E75B6','#ED7D31','#A9D18E','#C00000','#7030A0']
labels = ['Class_0','Class_1','Class_2','Class_3','Class_4']
for i, (c, l) in enumerate(zip(output_colors, labels)):
    y_pos = 5.8 - i * 0.9
    box = FancyBboxPatch((14.1, y_pos - 0.25), 1.6, 0.5,
                          boxstyle="round,pad=0.05",
                          facecolor=c, edgecolor='#333333',
                          linewidth=1.0, alpha=0.85, zorder=3)
    ax.add_patch(box)
    ax.text(14.9, y_pos, l, ha='center', va='center',
            fontsize=8.5, fontweight='bold', color='white', zorder=4)
    ax.annotate('', xy=(14.1, y_pos), xytext=(13.6, 4.0),
                arrowprops=dict(arrowstyle='->', color='#999999',
                                lw=0.8, connectionstyle='arc3,rad=0'),
                zorder=2)

# ── 图例 ──────────────────────────────────────────────────
legend_items = [
    mpatches.Patch(facecolor='#E8F5E9', edgecolor='#2E7D32', linewidth=1.5, label='UNI Backbone (Frozen, 303M params)'),
    mpatches.Patch(facecolor='#FF8A65', edgecolor='#E64A19', linewidth=1.5, label='LoRA Adapter (Trainable, r=16, 1.57M params)'),
    mpatches.Patch(facecolor='#E3F2FD', edgecolor='#333333', linewidth=1.5, label='Linear Head (Trainable, 5K params)'),
]
ax.legend(handles=legend_items, loc='lower center',
           bbox_to_anchor=(0.5, -0.02), ncol=3,
           fontsize=9, frameon=True, framealpha=0.9)

ax.set_title('UNI + LoRA Architecture for Few-shot Cell Nucleus Classification\n'
              'Total Trainable: 1,577,989 params (0.52% of 307M)',
              fontsize=13, fontweight='bold', pad=15)

plt.tight_layout()
plt.savefig("figures/fig0_architecture.png", dpi=150,
             bbox_inches="tight", facecolor='white')
plt.close()
print("✓ 已保存 figures/fig0_architecture.png")