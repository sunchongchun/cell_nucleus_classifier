import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter
import shutil

TRAIN_DIR    = "data/train_few_shot"
TRAIN_HR_DIR = "data/train_hr"          # 处理后保存到这里
CLASSES      = ["Class_0", "Class_1", "Class_2", "Class_3", "Class_4"]
TARGET_SIZE  = 128   # 先放大到128，保留更多细节再给模型处理成224

def enhance_image(img: Image.Image, target_size: int) -> Image.Image:
    """
    双三次插值放大 + Unsharp Masking 锐化
    模拟超分辨率效果
    """
    # 双三次插值放大
    img_large = img.resize((target_size, target_size),
                            Image.Resampling.BICUBIC)
    # Unsharp Masking：增强边缘，让细胞核边界更清晰
    img_sharp = img_large.filter(
        ImageFilter.UnsharpMask(radius=1.5, percent=150, threshold=2)
    )
    return img_sharp

def main():
    total = 0
    for cls in CLASSES:
        src_dir = Path(TRAIN_DIR) / cls
        dst_dir = Path(TRAIN_HR_DIR) / cls
        dst_dir.mkdir(parents=True, exist_ok=True)

        for fp in sorted(src_dir.glob("*.png")) + \
                  sorted(src_dir.glob("*.jpg")):
            img = Image.open(fp).convert("RGB")
            img_enhanced = enhance_image(img, TARGET_SIZE)
            img_enhanced.save(dst_dir / fp.name)
            total += 1

    print(f"处理完成，共 {total} 张")
    print(f"原始尺寸: 32×32  →  处理后: {TARGET_SIZE}×{TARGET_SIZE}")
    print(f"保存到: {TRAIN_HR_DIR}")

    # 对比显示原图和处理后的图
    sample = Image.open(list((Path(TRAIN_DIR)/"Class_0").glob("*.png"))[0]).convert("RGB")
    sample_hr = enhance_image(sample, TARGET_SIZE)
    print(f"\n原图尺寸: {sample.size}")
    print(f"处理后尺寸: {sample_hr.size}")

if __name__ == "__main__":
    main()