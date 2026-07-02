#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SAHI 滑动窗口批量预测脚本 - 遥感大图专用 (带地理坐标SHP导出)
==============================================================
核心流程：
  1. 加载训练好的 YOLO 模型
  2. 遍历目录下所有TIF/JPG/PNG大图
  3. 每张大图 → 滑动切片 → SAHI推理 → NMS合并
  4. 检测框像素坐标 × TIF GeoTransform → 地理坐标 → 导出SHP
  5. 汇总报告 (每张图+全局统计)
  6. 合并所有SHP为一个总SHP

用法：
  python predict_sahi.py --dir ./images/ --output result/

依赖：sahi ultralytics gdal
"""

import argparse
import os
import sys
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sahi import AutoDetectionModel

from osgeo import gdal, ogr, osr
gdal.SetConfigOption("GTIFF_SRS_SOURCE", "EPSG")
gdal.UseExceptions()
ogr.UseExceptions()


def parse_args():
    parser = argparse.ArgumentParser(description="SAHI 滑动窗口批量预测 + 地理坐标SHP导出")
    parser.add_argument(
        "--dir", default=r"E:\Users\zhuawawa\Desktop\UAV-location\test",
        help="待预测的图片目录 (支持 .tif/.jpg/.png)"
    )
    parser.add_argument(
        "--weights",
        default=r"E:\experiment\YOLOv26\runs\detect\train-9\weights\best.pt",
        help="训练好的 YOLO 权重路径 (.pt)"
    )
    parser.add_argument("--output", default="predictions", help="输出目录 (默认: predictions)")
    parser.add_argument(
        "--tile-size", type=int, default=640,
        help="切片大小 (默认: 640, 应与训练 imgsz 一致)"
    )
    parser.add_argument(
        "--overlap", type=float, default=0.1,
        help="切片重叠比例 0.0~1.0 (默认: 0.1, 即 10%%)"
    )
    parser.add_argument(
        "--conf", type=float, default=0.4,
        help="置信度阈值 (默认: 0.25)"
    )
    parser.add_argument(
        "--iou", type=float, default=0.5,
        help="NMS IoU 阈值 (默认: 0.5)"
    )
    parser.add_argument(
        "--device", default="cuda:0",
        help="推理设备 (默认: cuda:0, CPU 用 cpu)"
    )
    parser.add_argument(
        "--no-csv", action="store_true",
        help="不生成CSV汇总报告"
    )
    return parser.parse_args()


def collect_images(image_dir):
    """收集目录下所有图片文件"""
    extensions = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise NotADirectoryError(f"目录不存在: {image_dir}")
    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in extensions and p.is_file()
    )
    return images


def get_geo_transform(tif_path):
    """从TIF读取GeoTransform和投影，返回 (geotransform, srs_wkt)"""
    ds = gdal.Open(str(tif_path))
    if ds is None:
        return None, None
    gt = ds.GetGeoTransform()
    proj = ds.GetProjection()
    ds = None
    return gt, proj


def pixel_to_geo(px, py, geotransform):
    """
    TIF像素坐标 → 地理坐标 (经度, 纬度)
    GeoTransform: (origin_x, pixel_width, 0, origin_y, 0, -pixel_height)
    """
    origin_x, pixel_width, row_rot, origin_y, col_rot, pixel_height = geotransform
    geo_x = origin_x + px * pixel_width + py * row_rot
    geo_y = origin_y + px * col_rot + py * pixel_height
    return geo_x, geo_y


def export_detections_to_shp(detections, geotransform, srs_wkt, shp_path, img_name):
    """
    将检测框导出为SHP文件 (多边形, 地理坐标)
    detections: list of (x1, y1, x2, y2, class_name, confidence)
    """
    if not detections:
        return 0

    driver = ogr.GetDriverByName("ESRI Shapefile")
    if driver is None:
        print("  [WARN] ESRI Shapefile driver not available")
        return 0

    if Path(shp_path).exists():
        driver.DeleteDataSource(str(shp_path))

    ds = driver.CreateDataSource(str(shp_path))
    srs = osr.SpatialReference()
    if srs_wkt:
        srs.ImportFromWkt(srs_wkt)
    else:
        srs.ImportFromEPSG(4326)

    layer = ds.CreateLayer("detections", srs, ogr.wkbPolygon)

    layer.CreateField(ogr.FieldDefn("img_name", ogr.OFTString))
    layer.CreateField(ogr.FieldDefn("class", ogr.OFTString))
    layer.CreateField(ogr.FieldDefn("conf", ogr.OFTReal))
    layer.CreateField(ogr.FieldDefn("x1_px", ogr.OFTInteger))
    layer.CreateField(ogr.FieldDefn("y1_px", ogr.OFTInteger))
    layer.CreateField(ogr.FieldDefn("x2_px", ogr.OFTInteger))
    layer.CreateField(ogr.FieldDefn("y2_px", ogr.OFTInteger))

    for (x1, y1, x2, y2, cls_name, conf) in detections:
        tl_lon, tl_lat = pixel_to_geo(x1, y1, geotransform)
        tr_lon, tr_lat = pixel_to_geo(x2, y1, geotransform)
        br_lon, br_lat = pixel_to_geo(x2, y2, geotransform)
        bl_lon, bl_lat = pixel_to_geo(x1, y2, geotransform)

        ring = ogr.Geometry(ogr.wkbLinearRing)
        ring.AddPoint(tl_lon, tl_lat)
        ring.AddPoint(tr_lon, tr_lat)
        ring.AddPoint(br_lon, br_lat)
        ring.AddPoint(bl_lon, bl_lat)
        ring.AddPoint(tl_lon, tl_lat)

        poly = ogr.Geometry(ogr.wkbPolygon)
        poly.AddGeometry(ring)

        feat = ogr.Feature(layer.GetLayerDefn())
        feat.SetField("img_name", img_name)
        feat.SetField("class", cls_name)
        feat.SetField("conf", float(conf))
        feat.SetField("x1_px", int(x1))
        feat.SetField("y1_px", int(y1))
        feat.SetField("x2_px", int(x2))
        feat.SetField("y2_px", int(y2))
        feat.SetGeometry(poly)
        layer.CreateFeature(feat)
        feat = None

    ds = None
    return len(detections)


def merge_all_shps(shp_dir, merged_path):
    """合并目录下所有SHP文件为一个总SHP"""
    shp_files = sorted(Path(shp_dir).glob("*.shp"))
    if not shp_files:
        print("[WARN] 没有找到SHP文件可合并")
        return 0

    driver = ogr.GetDriverByName("ESRI Shapefile")
    if Path(merged_path).exists():
        driver.DeleteDataSource(str(merged_path))

    first_ds = ogr.Open(str(shp_files[0]))
    first_layer = first_ds.GetLayer(0)
    srs = first_layer.GetSpatialRef()
    layer_defn = first_layer.GetLayerDefn()

    merged_ds = driver.CreateDataSource(str(merged_path))
    merged_layer = merged_ds.CreateLayer("all_detections", srs, ogr.wkbPolygon)

    for i in range(layer_defn.GetFieldCount()):
        merged_layer.CreateField(layer_defn.GetFieldDefn(i))

    first_ds = None

    total = 0
    for shp_file in shp_files:
        src_ds = ogr.Open(str(shp_file))
        src_layer = src_ds.GetLayer(0)
        for feat in src_layer:
            merged_layer.CreateFeature(feat)
            total += 1
        src_ds = None

    merged_ds = None
    return total


def main():
    args = parse_args()

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"权重不存在: {args.weights}")

    images = collect_images(args.dir)
    if not images:
        print(f"[ERROR] 目录下没有找到图片: {args.dir}")
        sys.exit(1)
    print(f"[OK] 找到 {len(images)} 张图片")

    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.weights,
        confidence_threshold=args.conf,
        device=args.device,
    )
    print(f"[OK] 模型加载完成: {args.weights}")
    print(f"     设备: {args.device}  |  切片: {args.tile_size}x{args.tile_size}  |  重叠: {args.overlap}")
    print(f"     置信度阈值: {args.conf}  |  NMS IoU: {args.iou}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    shp_dir = output_dir / "shp"
    shp_dir.mkdir(exist_ok=True)
    vis_dir = output_dir / "visual"
    vis_dir.mkdir(exist_ok=True)

    global_class_counts = Counter()
    global_total = 0
    per_image_report = []

    for idx, img_path in enumerate(images, 1):
        img_name = img_path.stem
        print(f"\n{'='*60}")
        print(f"[{idx}/{len(images)}] {img_path.name}")
        print(f"{'='*60}")

        geotransform, srs_wkt = get_geo_transform(str(img_path))
        if geotransform is None:
            print(f"  [WARN] 无法读取地理坐标，跳过SHP导出")
        else:
            print(f"  GeoTransform: origin=({geotransform[0]:.4f},{geotransform[3]:.4f}) "
                  f"px_size=({geotransform[1]:.6f},{geotransform[5]:.6f})")

        # 打开 GDAL 数据集但不读入内存 (后续逐 tile 按需读取)
        ds = gdal.Open(str(img_path))
        img_w = ds.RasterXSize
        img_h = ds.RasterYSize
        n_bands = ds.RasterCount
        print(f"  图片尺寸: {img_w}x{img_h}  band={n_bands}")

        # 滑动切片参数
        tile = args.tile_size
        stride = int(tile * (1 - args.overlap))
        stride = max(stride, tile // 2)
        n_cols = math.ceil((img_w - tile) / stride) + 1 if img_w > tile else 1
        n_rows = math.ceil((img_h - tile) / stride) + 1 if img_h > tile else 1
        # 边界调整：最后一片对齐边缘
        total_slices = n_rows * n_cols
        print(f"  切片: {n_rows}行 x {n_cols}列 = {total_slices}片  (stride={stride})")

        # 收集所有检测框（坐标偏移到全图坐标系）
        all_detections = []
        slice_idx = 0
        for row in range(n_rows):
            y_start = row * stride
            if y_start + tile > img_h:
                y_start = img_h - tile
            for col in range(n_cols):
                x_start = col * stride
                if x_start + tile > img_w:
                    x_start = img_w - tile
                slice_idx += 1
                if slice_idx % 20 == 0 or slice_idx == 1 or slice_idx == total_slices:
                    print(f"    切片 [{slice_idx}/{total_slices}]  ({row+1},{col+1})  offset=({x_start},{y_start})")

                # GDAL 按需读取 tile，不加载全图
                bands = []
                for b in range(1, min(n_bands, 3) + 1):
                    band = ds.GetRasterBand(b)
                    bands.append(band.ReadAsArray(x_start, y_start, tile, tile))
                if n_bands == 1:
                    chip = np.stack([bands[0]] * 3, axis=-1)
                else:
                    chip = np.stack(bands[:3], axis=-1)

                # 直接用 SAHI 模型推理，无需 get_sliced_prediction 二次切片
                detection_model.perform_inference(chip)
                detection_model.convert_original_predictions(
                    shift_amount=[[0, 0]],
                    full_shape=[tile, tile],
                )
                for pred in detection_model.object_prediction_list:
                    bx1, by1, bx2, by2 = pred.bbox.to_voc_bbox()
                    all_detections.append((
                        bx1 + x_start, by1 + y_start,
                        bx2 + x_start, by2 + y_start,
                        pred.category.name,
                        pred.score.value,
                    ))

        # 全局 NMS 去重（按类别分组）
        print(f"  切片推理完成, 共 {len(all_detections)} 个候选框, 全局NMS去重...")
        groups = defaultdict(list)
        for det in all_detections:
            groups[det[4]].append(det)
        detections = []
        for cls_name, dets in groups.items():
            scores = np.array([d[5] for d in dets], dtype=np.float32)
            order = np.argsort(scores)[::-1]
            keep = []
            if len(dets) > 0:
                boxes = np.array([[d[0], d[1], d[2], d[3]] for d in dets], dtype=np.float32)
                x1 = boxes[:, 0]; y1 = boxes[:, 1]; x2 = boxes[:, 2]; y2 = boxes[:, 3]
                areas = (x2 - x1 + 1) * (y2 - y1 + 1)
                while order.size > 0:
                    i = order[0]; keep.append(i)
                    xx1 = np.maximum(x1[i], x1[order[1:]])
                    yy1 = np.maximum(y1[i], y1[order[1:]])
                    xx2 = np.minimum(x2[i], x2[order[1:]])
                    yy2 = np.minimum(y2[i], y2[order[1:]])
                    inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
                    ovr = inter / (areas[i] + areas[order[1:]] - inter)
                    order = order[np.where(ovr <= args.iou)[0] + 1]
                for idx in keep:
                    detections.append(dets[idx])

        n = len(detections)
        print(f"  检测到: {n} 个目标")

        img_class_counts = Counter(d[4] for d in detections)
        if img_class_counts:
            for cls_name, count in img_class_counts.most_common():
                print(f"    {cls_name}: {count}")

        # 可视化（用缩略图，GDAL 下采样读取避免全图加载）
        try:
            from PIL import Image, ImageDraw
            scale = max(1, img_w // 2000)
            small_w = img_w // scale; small_h = img_h // scale

            # GDAL 直接读取下采样版本，不加载全图
            vis_bands = []
            for b in range(1, min(n_bands, 3) + 1):
                band = ds.GetRasterBand(b)
                vis_bands.append(band.ReadAsArray(
                    0, 0, img_w, img_h,
                    buf_xsize=small_w, buf_ysize=small_h,
                ))
            if n_bands == 1:
                vis_arr = np.stack([vis_bands[0]] * 3, axis=-1)
            else:
                vis_arr = np.stack(vis_bands[:3], axis=-1)
            img_pil = Image.fromarray(vis_arr)
            draw = ImageDraw.Draw(img_pil)
            for d in detections:
                x1, y1, x2, y2, cls_name, conf = d
                draw.rectangle([x1/scale, y1/scale, x2/scale, y2/scale], outline="red", width=2)
                draw.text((x1/scale, y1/scale-10), f"{cls_name} {conf:.2f}", fill="red")
            vis_path = vis_dir / f"{img_name}_visual.jpg"
            img_pil.save(str(vis_path), "JPEG", quality=85)
            print(f"  可视化: {vis_path.name}")
        except Exception as e:
            print(f"  [WARN] 可视化失败: {e}")

        if geotransform is not None and detections:
            shp_path = shp_dir / f"{img_name}.shp"
            n_shp = export_detections_to_shp(detections, geotransform, srs_wkt, str(shp_path), img_name)
            print(f"  SHP导出: {shp_path.name} ({n_shp} 个多边形)")
        elif geotransform is None:
            print(f"  SHP导出: 跳过 (无地理坐标)")

        ds = None  # 关闭数据集

        global_total += n
        global_class_counts.update(img_class_counts)
        per_image_report.append((img_path.name, n, dict(img_class_counts)))

    print(f"\n{'='*60}")
    print(f"  合并SHP...")
    merged_shp = output_dir / "all_detections.shp"
    n_merged = merge_all_shps(str(shp_dir), str(merged_shp))
    print(f"  总SHP: {merged_shp.name} ({n_merged} 个多边形)")

    print(f"\n{'='*60}")
    print(f"  全局汇总报告")
    print(f"{'='*60}")
    print(f"  处理图片数: {len(images)}")
    print(f"  总检测目标: {global_total}")
    print(f"  平均每图: {global_total / len(images):.1f}")

    if global_class_counts:
        print(f"\n  各类别总数:")
        for cls_name, count in global_class_counts.most_common():
            print(f"    {cls_name}: {count}")

    if not args.no_csv:
        csv_path = output_dir / "report.csv"
        with open(str(csv_path), "w", encoding="utf-8-sig") as f:
            f.write("filename,total," + ",".join(
                cls for cls, _ in global_class_counts.most_common()) + "\n")
            for fname, total, cls_cnt in per_image_report:
                f.write(f"{fname},{total}")
                for cls, _ in global_class_counts.most_common():
                    f.write(f",{cls_cnt.get(cls, 0)}")
                f.write("\n")
        print(f"\n  CSV报告: {csv_path}")

    print(f"\n  输出目录: {output_dir.resolve()}")
    print(f"  |-- visual/   可视化结果")
    print(f"  |-- shp/       每张图的SHP")
    print(f"  |-- all_detections.shp  合并SHP")
    print(f"  |-- report.csv  汇总CSV")


if __name__ == "__main__":
    main()
