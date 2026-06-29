# YOLOv26 遥感大图目标检测

基于 **Ultralytics YOLOv26 / YOLOE-2.6** 的遥感大图目标检测与分割工具箱。支持从标注、切片、训练到滑动窗口预测（SAHI）及地理坐标导出的完整流程。

---

## 数据集构建

### 标注格式

使用 [Labelme](https://github.com/wkentaro/labelme) 标注目标边界框，输出 JSON 文件。

### 目录结构

```text
raw_data/
├── scene_001.tif       # 遥感大图
├── scene_001.json      # Labelme 标注
├── scene_002.tif
└── scene_002.json
```

### 标注转换

`json2yolo.py` 将 Labelme JSON 转换为 YOLO 格式的 TXT 标签文件：

```bash
python json2yolo.py
```

YOLO 标签格式（归一化坐标）：

```text
<class_id> <cx> <cy> <width> <height>
```

### 大图切片

`slice_dataset.py` 将大图与标签同步切割为训练用的小切片：

```bash
python slice_dataset.py --dir raw_data/ --output sliced_data/
保证同名图片和标注都在dir文件夹中
```

切片输出目录结构：

```text
sliced_data/
├── data.yaml           # Ultralytics 数据集配置
├── images/
│   ├── train/          # 训练集切片 (80%)
│   └── val/            # 验证集切片 (20%)
└── labels/
    ├── train/
    └── val/
```

---

## 依赖

| 依赖 | 用途 |
|------|------|
| `ultralytics` | YOLOv26 / YOLOE-2.6 模型训练与推理 |
| `sahi` | 大图滑动窗口切片推理 |
| `torch` | 深度学习框架 |
| `opencv-python` | 图像处理 |
| `gdal` | 遥感影像地理坐标读写 |
| `Pillow` | 图像可视化输出 |

一键安装主要依赖：

```bash
pip install ultralytics sahi
```

安装全部依赖（含 GDAL）：

```bash
pip install ultralytics sahi opencv-python Pillow gdal
```

或双击运行 `install_sahi.bat`。

---

## 各模块说明

### `train.py` — 模型训练

加载预训练 YOLOv26 权重，在切片后的数据集上训练检测模型。

```bash
python train.py
```

- 默认加载 `yolo26n.pt` 预训练权重
- 训练数据指向切片后的 `data.yaml`
- 支持自定义 `epochs`、`imgsz`、`batch` 等参数

### `predict_sahi.py` — SAHI 滑动窗口预测

对任意大小的遥感大图进行滑动窗口推理，支持地理坐标（GeoTransform）自动提取与 SHP 导出。

```bash
python predict_sahi.py --dir ./images/ --weights best.pt --output predictions/
```

**核心功能：**
- 自动切片 → 逐片推理 → 坐标映射回大图
- 全局 NMS 去重
- 地理坐标导出为 ESRI Shapefile（`.shp`）
- 按类别统计目标数量，生成 CSV 报告
- 合并所有 SHP 为单一 `all_detections.shp`

**参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--dir` | 指定目录 | 待预测图片文件夹 |
| `--weights` | `best.pt` | 模型权重路径 |
| `--output` | `predictions/` | 输出目录 |
| `--tile-size` | 640 | 切片大小 |
| `--overlap` | 0.2 | 切片重叠比例 |
| `--conf` | 0.4 | 置信度阈值 |
| `--iou` | 0.5 | NMS IoU 阈值 |
| `--device` | `cuda:0` | 推理设备 |

### `slice_dataset.py` — 数据切片预处理

将遥感大图与 YOLO 标签同步切割为训练用小切片。

```bash
# 单张大图
python slice_dataset.py --image big.tif --label big.txt --output sliced_data/

# 批量处理目录
python slice_dataset.py --dir raw_data/ --output sliced_data/
```

**参数：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--image` | — | 单张大图路径 |
| `--label` | — | 对应 YOLO 标签（可选） |
| `--dir` | — | 批量处理文件夹 |
| `--output` | `sliced_dataset1` | 输出目录 |
| `--tile-size` | 640 | 切片大小 |
| `--overlap` | 0.0 | 重叠比例（训练阶段建议 0） |
| `--val-split` | 0.2 | 验证集比例 |
| `--skip-empty` | True | 跳过无目标切片 |
| `--min-object` | 1 | 每切片最少目标数 |

### `json2yolo.py` — 标注格式转换

将 Labelme JSON 标注转换为 YOLO TXT 格式。**使用前需在脚本内修改 `IMG_DIR` 和 `CLASS_MAP` 配置。**

```bash
python json2yolo.py
```

### `copy_cordinate.py` — 地理坐标复制

将一张 TIF 的地理坐标（GeoTransform、投影信息）复制到另一张 TIF 上。

```bash
python copy_cordinate.py
```

**使用前需在脚本内修改 `imgfile`（源）和 `outfile`（目标）路径。**

### `install_sahi.bat` — 依赖安装脚本

Windows 批处理脚本，一键安装 SAHI 及依赖。双击运行即可。

### `main.py` — 模型快速测试

YOLO 模型加载、分割/检测推理的快速测试入口文件，用于交互式调试。

### `data.yaml` — COCO8 示例数据集配置

Ultralytics 数据集配置文件（COCO8 示例），用于测试环境。

---

## 如何使用该项目

### 完整工作流程

```text
1. 数据准备
   ├── 用 Labelme 标注大图 → JSON
   └── json2yolo.py 转换为 YOLO TXT

2. 数据切片
   └── slice_dataset.py 切割大图为 640×640 切片

3. 模型训练
   ├── 编辑 data.yaml 填写实际类别名称
   └── train.py 启动训练

4. 大图推理
   └── predict_sahi.py 滑动窗口推理 + 地理坐标导出
```

### 快速上手指南

```bash
# 1. 安装依赖
pip install ultralytics sahi

# 2. 标注转换（先修改 json2yolo.py 内路径）
python json2yolo.py

# 3. 大图切片
python slice_dataset.py --dir raw_data/ --output sliced_data/ --tile-size 640

# 4. 编辑 data.yaml 中的类别名称

# 5. 训练模型
python train.py

# 6. 滑动窗口预测
python predict_sahi.py --dir ./test_images/ --weights runs/detect/train/weights/best.pt --output predictions/
```

---

## 注意事项

- 切片大小 `tile-size` 必须与训练 `imgsz`、预测 `--tile-size` 保持一致，通常为 640
- 预测阶段建议 `--overlap 0.2` 以覆盖边缘目标，训练阶段设置 `--overlap 0`
- 使用 `predict_sahi.py` 时，TIF 格式的图片会自动提取地理坐标生成 SHP；JPG/PNG 图片跳过坐标导出
- `json2yolo.py` 和 `copy_cordinate.py` 需在脚本内硬编码路径后再运行，未提供命令行参数
- 项目根目录下的 `Ultralytics/` 文件夹为 Ultralytics 运行时配置文件，无需手动修改
