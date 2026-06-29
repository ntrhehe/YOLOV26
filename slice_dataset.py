"""
遥感大图切片工具 - 训练数据预处理
==========================================
s输入：
1dir文件夹：包括同名的jpg和对应的标注（在同一文件夹）
功能：
  1. 将大图滑动切分成 tile_size × tile_size 的小切片
  2. 如果提供了大图标注文件 (YOLO 格式)，自动切割标签坐标
  3. 输出符合 Ultralytics 训练格式的目录结构

目录结构（输出）：
  output_dir/
  ├── images/
  │   ├── train/
  │   └── val/
  └── labels/
      ├── train/
      └── val/

用法：
  # 仅切图 (无标签)
  python slice_dataset.py --image big.tif --output sliced_data/

  # 切图 + 切标签 (大图上已标注)
  python slice_dataset.py --image big.tif --label big.txt --output sliced_data/

  # 批量处理一个文件夹
  python slice_dataset.py --dir ./raw_images/ --output sliced_data/
"""

import argparse
import os
import random
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="遥感大图切片预处理")
    parser.add_argument("--image", help="单张大图路径")
    parser.add_argument("--label", help="对应的 YOLO 标签路径 (可选)")
    parser.add_argument("--dir",default=r'E:\Users\zhuawawa\Desktop\yolo_label\0627', help="批量处理：包含大图的文件夹")
    parser.add_argument("--output", default=r"E:\Users\zhuawawa\Desktop\yolo_label\0627\sliced_dataset1", help="输出目录")
    parser.add_argument("--tile-size", type=int, default=640, help="切片大小 (默认 640)")
    parser.add_argument("--overlap", type=float, default=0.0,
                        help="训练切片重叠比例 (默认 0, 训练阶段通常不重叠)")
    parser.add_argument("--val-split", type=float, default=0.2,
                        help="验证集比例 (默认 0.1)")
    parser.add_argument("--min-object", type=int, default=1,
                        help="最小目标数: 丢弃空白或目标太少的切片 (默认 1)")
    parser.add_argument("--skip-empty", action="store_true", default=True,
                        help="跳过无目标切片 (默认开启)")
    parser.add_argument("--keep-empty-ratio", type=float, default=0.0,
                        help="保留空白切片作为负样本的比例 0.0~1.0 (默认 0.0 即全部丢弃)")
    return parser.parse_args()


def read_yolo_labels(label_path):
    """读取 YOLO 格式标签: class_id cx cy w h (归一化)"""
    labels = []
    if not Path(label_path).exists():
        return labels
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                labels.append([float(x) for x in parts[:5]])
    return labels


def slice_image_and_labels(image_path, label_path=None, tile_size=640,
                           overlap=0.0, min_object=1, skip_empty=True,
                           keep_empty_ratio=0.0):
    """
    切分大图及对应标签。

    keep_empty_ratio: 保留空白切片作为负样本的比例 (0.0~1.0)
                      > 0 时从被丢弃的空白切片中按比例随机抽样保留

    返回: [(tile_img, tile_labels, x_offset, y_offset), ...]
        tile_labels 中坐标为相对于 tile 的 YOLO 归一化坐标
    """
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"[WARN] 无法读取图片: {image_path}")
        return []

    h, w = img.shape[:2]
    stride = int(tile_size * (1 - overlap))

    # 读取大图标签
    all_labels = read_yolo_labels(label_path) if label_path else []

    tiles = []
    empty_tiles = []  # 收集被丢弃的空白切片

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            # 计算切片坐标 (边界对齐)
            x1 = x
            y1 = y
            x2 = min(x1 + tile_size, w)
            y2 = min(y1 + tile_size, h)

            # 如果切片不够大 (边缘)，回退保证 tile_size 大小
            if x2 - x1 < tile_size:
                x1 = w - tile_size
                x2 = w
            if y2 - y1 < tile_size:
                y1 = h - tile_size
                y2 = h

            # x1, y1 可能因回退变负 (图片太小)
            if x1 < 0 or y1 < 0:
                continue

            tile_img = img[y1:y2, x1:x2].copy()

            # 切割标签：找出目标边界框与当前切片相交的
            tile_labels = []
            if all_labels:
                for lab in all_labels:
                    cls_id, cx, cy, bw, bh = lab
                    # 转为像素坐标 (大图绝对坐标)
                    abs_cx = cx * w
                    abs_cy = cy * h
                    abs_bw = bw * w
                    abs_bh = bh * h

                    box_x1 = abs_cx - abs_bw / 2
                    box_y1 = abs_cy - abs_bh / 2
                    box_x2 = abs_cx + abs_bw / 2
                    box_y2 = abs_cy + abs_bh / 2

                    # 计算与切片的交集
                    inter_x1 = max(box_x1, x1)
                    inter_y1 = max(box_y1, y1)
                    inter_x2 = min(box_x2, x2)
                    inter_y2 = min(box_y2, y2)

                    if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
                        continue  # 不相交

                    # 转为 tile 内归一化坐标
                    tile_cx = ((inter_x1 + inter_x2) / 2 - x1) / tile_size
                    tile_cy = ((inter_y1 + inter_y2) / 2 - y1) / tile_size
                    tile_bw = (inter_x2 - inter_x1) / tile_size
                    tile_bh = (inter_y2 - inter_y1) / tile_size

                    # 裁剪在 tile 边界内的 bbox
                    tile_cx = np.clip(tile_cx, 0, 1)
                    tile_cy = np.clip(tile_cy, 0, 1)
                    tile_bw = np.clip(tile_bw, 0, 1)
                    tile_bh = np.clip(tile_bh, 0, 1)

                    if tile_bw > 0.001 and tile_bh > 0.001:
                        tile_labels.append([int(cls_id), tile_cx, tile_cy, tile_bw, tile_bh])

            # 过滤空切片
            if skip_empty and len(tile_labels) < min_object:
                if keep_empty_ratio > 0:
                    empty_tiles.append((tile_img, tile_labels, x1, y1))
                continue

            tiles.append((tile_img, tile_labels, x1, y1))

    # 按比例随机保留空白切片作为负样本
    if keep_empty_ratio > 0 and empty_tiles:
        n_keep = max(1, int(len(empty_tiles) * keep_empty_ratio))
        random.shuffle(empty_tiles)
        tiles.extend(empty_tiles[:n_keep])
        print(f"    [负样本] 保留 {n_keep}/{len(empty_tiles)} 个空白切片")

    return tiles


def save_tile(tile_img, tile_labels, output_dir, split, img_name, tile_idx):
    """保存单个切片图片和标签"""
    tile_name = f"{img_name}_tile_{tile_idx:04d}"

    img_dir = Path(output_dir) / "images" / split
    label_dir = Path(output_dir) / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(img_dir / f"{tile_name}.jpg"), tile_img)

    if tile_labels:
        with open(label_dir / f"{tile_name}.txt", "w") as f:
            for lab in tile_labels:
                f.write(f"{lab[0]} {lab[1]:.6f} {lab[2]:.6f} {lab[3]:.6f} {lab[4]:.6f}\n")
    else:
        # 无标签也写空文件 (Ultralytics 需要)
        (label_dir / f"{tile_name}.txt").touch()

    return tile_name


def process_single_image(image_path, label_path, args):
    """处理单张大图"""
    print(f"\n[..] 切片: {image_path}")
    tiles = slice_image_and_labels(
        image_path, label_path,
        tile_size=args.tile_size,
        overlap=args.overlap,
        min_object=args.min_object,
        skip_empty=args.skip_empty,
        keep_empty_ratio=args.keep_empty_ratio,
    )

    img_name = Path(image_path).stem
    random.shuffle(tiles)

    n_val = max(1, int(len(tiles) * args.val_split))
    train_tiles = tiles[n_val:]
    val_tiles = tiles[:n_val]

    for split, split_tiles in [("train", train_tiles), ("val", val_tiles)]:
        for idx, (tile_img, tile_labels, x_off, y_off) in enumerate(split_tiles):
            save_tile(tile_img, tile_labels, args.output, split, img_name, idx)

    print(f"    -> 训练集: {len(train_tiles)} 切片, 验证集: {len(val_tiles)} 切片")
    return len(tiles)


def generate_data_yaml(output_dir, class_names):
    """生成 Ultralytics data.yaml"""
    yaml_path = Path(output_dir) / "data.yaml"
    lines = [
        f"path: {Path(output_dir).resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for i, name in enumerate(class_names):
        lines.append(f"  {i}: {name}")

    yaml_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] 生成 dataset 配置: {yaml_path}")


def main():
    args = parse_args()

    # 收集要处理的图片
    image_files = []
    if args.image:
        image_files.append((args.image, args.label))
    elif args.dir:
        dir_path = Path(args.dir)
        for ext in ["*.tif", "*.tiff", "*.jpg", "*.jpeg", "*.png"]:
            for img_path in dir_path.glob(f"**/{ext}"):
                # 尝试找同名标签
                label_path = img_path.with_suffix(".txt")
                if not label_path.exists():
                    label_path = None
                image_files.append((str(img_path), str(label_path) if label_path else None))
    else:
        print("请指定 --image 或 --dir")
        return

    total_tiles = 0
    for img_path, lab_path in image_files:
        total_tiles += process_single_image(img_path, lab_path, args)

    print(f"\n{'='*50}")
    print(f"  切片完成！总计 {total_tiles} 个切片")
    print(f"  输出目录: {Path(args.output).resolve()}")
    print(f"{'='*50}")

    # 生成 data.yaml (假设类别需要用户手动填写)
    print("\n[提示] 请在输出目录中编辑 data.yaml 填写实际类别名")
    generate_data_yaml(args.output, ["class_0", "class_1"])

    print("\n下一步:")
    print(f"  1. 编辑 {Path(args.output) / 'data.yaml'} 修改 class names")
    print(f"  2. 训练: model.train(data='{Path(args.output) / 'data.yaml'}', epochs=100)")


if __name__ == "__main__":
    main()
