# YoloTrain-ROCm

[English](README.en.md) | 中文

基于 C++20、HIP、rocBLAS 和 MIOpen 的 AMD GPU 单卡 YOLO 训练与验证引擎。支持 YOLOv8、YOLO11、YOLO26，兼容官方标准 `.pt` 权重。

## 使用

```bash
export PATH="$PWD/bin:$PATH"
yolo checks
yolo detect train model=yolo11n.pt data=coco8.yaml epochs=10 batch=4 device=0
yolo segment train model=yolov8n-seg.pt data=coco8-seg.yaml epochs=5 batch=4
yolo val model=runs/exp/weights/best.safetensors data=coco8.yaml
```

支持检测、实例分割、姿态、旋转框、分类，以及 YOLO26 语义分割和深度。使用 `model=*.yaml` 随机初始化。续训使用 `model=.../last.ckpt resume=True`。常用参数包括 `imgsz`、`batch`、`optimizer`、`amp`、`project` 和 `name`。

## 全量验证

每组最多 5 轮，指标达到初始权重基线减 3 个百分点时早停。以下为验证集结果，随训练更新。

<!-- results:start -->

| 模型 | 任务 | 数据集 | 已完成轮次 | 最新精度 | 初始基线 | 差值（百分点） | 状态 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| yolov8n | 目标检测 | COCO2017 | 1 | 34.28% | 36.30% | -2.02 | 手动跳过 |
| yolo11n | 目标检测 | COCO2017 | 1 | 35.97% | 38.33% | -2.35 | 达标早停 |
| yolo26n | 目标检测 | COCO2017 | 1 | 38.00% | 38.92% | -0.92 | 达标早停 |
| yolov8n-seg | 实例分割 | COCO2017 | 1 | 27.80% | 28.18% | -0.38 | 本轮后停止 |
| yolo11n-seg | 实例分割 | COCO2017 | 1 | 29.22% | 29.88% | -0.66 | 达标早停 |
| yolo26n-seg | 实例分割 | COCO2017 | 1 | 31.31% | 30.40% | +0.90 | 达标早停 |
| yolov8n-pose | 姿态估计 | COCO Keypoints | 1 | 61.31% | 63.07% | -1.76 | 达标早停 |
| yolo11n-pose | 姿态估计 | COCO Keypoints | 1 | 61.08% | 63.28% | -2.20 | 达标早停 |
| yolo26n-pose | 姿态估计 | COCO Keypoints | 1 | 68.81% | 67.91% | +0.90 | 达标早停 |
| yolov8n-obb | 旋转框检测 | DOTA v1.0 | 1 | 30.65% | 33.40% | -2.76 | 达标早停 |
| yolo11n-obb | 旋转框检测 | DOTA v1.0 | 1 | 31.47% | 33.96% | -2.49 | 达标早停 |
| yolo26n-obb | 旋转框检测 | DOTA v1.0 | 5 | 29.38% | 33.77% | -4.39 | 完成，未达阈值 |

<!-- results:end -->

## 构建

需要 ROCm SDK、hipcc、rocBLAS、MIOpen、CMake、Ninja、yaml-cpp、libzip 和 OpenCV。

```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER="$(command -v hipcc)" -DGPU_ARCH=gfx1100 -DCMAKE_INSTALL_PREFIX="$PWD"
cmake --build build --target yolo
cmake --install build
```

## 范围与来源

单卡 GPU 训练。输出 `best.safetensors` 和 `last.ckpt`。实现与 Ultralytics 的损失、增强和指标计算存在差异。模型与数据配置来自 [Ultralytics](https://github.com/ultralytics/ultralytics)，权重来自 [Ultralytics Assets](https://github.com/ultralytics/assets)。许可证见 [LICENSE](LICENSE)。
