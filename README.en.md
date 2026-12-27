# YoloTrain-ROCm

English | [中文](README.md)

A single GPU YOLO training and validation engine for AMD GPUs, built with C++20, HIP, rocBLAS and MIOpen. Supports YOLOv8, YOLO11 and YOLO26 with standard official `.pt` weights.

## Usage

```bash
export PATH="$PWD/bin:$PATH"
yolo checks
yolo detect train model=yolo11n.pt data=coco8.yaml epochs=10 batch=4 device=0
yolo segment train model=yolov8n-seg.pt data=coco8-seg.yaml epochs=5 batch=4
yolo val model=runs/exp/weights/best.safetensors data=coco8.yaml
```

Tasks include detection, instance segmentation, pose, oriented boxes and classification, plus semantic segmentation and depth for YOLO26. Use `model=*.yaml` for random initialization. Resume with `model=.../last.ckpt resume=True`. Common options include `imgsz`, `batch`, `optimizer`, `amp`, `project` and `name`.

## Full dataset validation

Each run uses up to 5 epochs and stops when the metric reaches the initial weight baseline minus 3 percentage points. Results below use validation sets and are updated as training proceeds.

<!-- results:start -->

| Model | Task | Dataset | Epochs | mAP | Baseline | Δ (pp) | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| yolov8n | Detection | COCO2017 | 1 | 34.28% | 36.30% | -2.02 | Manually skipped |
| yolo11n | Detection | COCO2017 | 1 | 35.97% | 38.33% | -2.35 | Threshold reached |
| yolo26n | Detection | COCO2017 | 1 | 38.00% | 38.92% | -0.92 | Threshold reached |
| yolov8n-seg | Instance segmentation | COCO2017 | 1 | 27.80% | 28.18% | -0.38 | Stopped after epoch |
| yolo11n-seg | Instance segmentation | COCO2017 | 1 | 29.22% | 29.88% | -0.66 | Threshold reached |
| yolo26n-seg | Instance segmentation | COCO2017 | 1 | 31.31% | 30.40% | +0.90 | Threshold reached |
| yolov8n-pose | Pose | COCO Keypoints | 1 | 61.31% | 63.07% | -1.76 | Threshold reached |
| yolo11n-pose | Pose | COCO Keypoints | 1 | 61.08% | 63.28% | -2.20 | Threshold reached |
| yolo26n-pose | Pose | COCO Keypoints | 1 | 68.81% | 67.91% | +0.90 | Threshold reached |
| yolov8n-obb | Oriented boxes | DOTA v1.0 | 1 | 30.65% | 33.40% | -2.76 | Threshold reached |
| yolo11n-obb | Oriented boxes | DOTA v1.0 | 1 | 31.47% | 33.96% | -2.49 | Threshold reached |
| yolo26n-obb | Oriented boxes | DOTA v1.0 | 5 | 29.38% | 33.77% | -4.39 | Finished below threshold |

<!-- results:end -->

## Build

Requires ROCm SDK, hipcc, rocBLAS, MIOpen, CMake, Ninja, yaml-cpp, libzip and OpenCV.

```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER="$(command -v hipcc)" -DGPU_ARCH=gfx1100 -DCMAKE_INSTALL_PREFIX="$PWD"
cmake --build build --target yolo
cmake --install build
```

## Scope and sources

Single GPU training. Outputs `best.safetensors` and `last.ckpt`. Losses, augmentation and metric calculation differ from Ultralytics. Model and dataset configurations come from [Ultralytics](https://github.com/ultralytics/ultralytics), and weights from [Ultralytics Assets](https://github.com/ultralytics/assets). See [LICENSE](LICENSE).
