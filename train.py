# 学习时间 2026-6-4 19:38
from ultralytics import YOLO

if __name__ == '__main__':

    # 1. 加载预训练模型 (推荐使用最新的 YOLO26)
    model = YOLO("yolo26l.pt")

    # 2. 开始训练
    # data: 指向你的 yaml 文件
    # epochs: 训练轮数
    # imgsz: 输入图像尺寸
    # plots: 设置为 True 以生成训练图表和结果图

    results = model.train(
    data=r"E:\experiment\YOLOv26\sliced_dataset\data.yaml",
    epochs=100,
    imgsz=640,
    batch=8,
    plots=True,
    rect=True,
    workers=0
    )

    # 3. 训练完成后，在测试集/验证集上运行评估
    # 默认情况下，train 模式在每个 epoch 结束都会显示验证精度
    metrics = model.val()
    print(f"当前测试精度 (mAP50-95): {metrics.box.map}")



    # 4. 对新图像进行推理并显示结果
    # results = model.predict(source="path/to/test/images", save=True)
