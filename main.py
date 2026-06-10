from ultralytics import YOLO

# Create a new YOLO model from scratch
model = YOLO("yolo26n.yaml")

# Load a pretrained YOLO model (recommended for training)
model = YOLO("yolo26n.pt")

# Train the model using the 'coco8.yaml' dataset for 3 epochs
# results = model.train(data="coco.yaml", epochs=3)

# Evaluate the model's performance on the validation set
# results = model.val()

# Perform object detection on an image using the model

# results = model(r"C:\Users\zhuawawa\Pictures\Saved Pictures\微信图片_20220501142240.jpg")


# plot the results
# for result in results:
#     boxes = result.boxes  # Boxes object for bounding box outputs
#     masks = result.masks  # Masks object for segmentation masks outputs
#     keypoints = result.keypoints  # Keypoints object for pose outputs
#     probs = result.probs  # Probs object for classification outputs
#     obb = result.obb  # Oriented boxes object for OBB outputs
#     result.show()  # display to screen
#     result.save(filename="result.jpg")  # save to disk


from ultralytics import YOLO
import cv2
import numpy as np

# ======================
# 1. 加载模型
# ======================

# model = YOLO("best.pt")

# ======================
# 2. 读取大图
# ======================

# image_path = r"E:\Users\zhuawawa\Desktop\2026-04-30张家界烟田项目投标\烟株.tif"
#
# from PIL import Image
#
# image = Image.open(image_path).convert("RGB")
#
#
#
#
# from sahi import AutoDetectionModel
# from sahi.predict import get_sliced_prediction
#
# # 加载YOLO
# detection_model = AutoDetectionModel.from_pretrained(
#     model_type='ultralytics',
#     model_path='yolo26n.pt',
#     confidence_threshold=0.25,
#     device='cuda:0'
# )
#
# # 大图滑窗预测
# result = get_sliced_prediction(
#
#     image,
#     detection_model,
#
#     slice_height=640,
#     slice_width=640,
#
#     overlap_height_ratio=0.2,
#     overlap_width_ratio=0.2,
#
#     # postprocess_type="GREEDYNMM",
#     #
#     # postprocess_match_metric="IOS",
#     #
#     # postprocess_match_threshold=0.3
# )
#
# # 导出结果
# result.export_visuals(export_dir="output/")




###########################文本分割
from ultralytics import YOLO

# 1. 加载 YOLOE-26 分割模型 (例如 nano 或 large 版本)
model = YOLO(r"E:\experiment\YOLOv26\yoloe-26l-seg.pt")

# 2. 设置文本提示（定义你想要分割的物体）
model.set_classes(["tobacco", "small green leaf", "seedling"])

# 3. 对图像进行推理
image_path = r"E:\Users\zhuawawa\Desktop\2026-04-30张家界烟田项目投标\1.jpg"
results = model.predict(image_path)

# 4. 显示结果
# results[0].show()
for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    result.show()  # display to screen
    result.save(filename="result.jpg")  # save to disk