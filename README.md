# YoloTrain-ROCm

C++20 和 HIP 实现的单卡训练程序。服务器项目根目录为 `/root/YoloTrain-ROCm`，安装好的程序在 `bin/yolo`。计算使用 HIP、rocBLAS 和 MIOpen。网络训练、反向传播、损失与参数更新在 AMD GPU 执行。主机负责图像解码、增强、配置和文件读写、验证结果排序与统计。GPU 不可用时进程以非零状态退出。

## 在服务器上使用

```bash
cd /root/YoloTrain-ROCm
export PATH="$PWD/bin:$PATH"
yolo checks
yolo detect train model=yolo11n.pt data=coco8.yaml epochs=10 imgsz=640 batch=4 device=0
yolo train model=yolov8n.yaml data=coco8.yaml epochs=10 device=0
yolo train model=yolo26n.pt data=coco8.yaml project=runs/exp name=demo epochs=2 batch=2
yolo val model=runs/exp/demo/weights/best.safetensors data=coco8.yaml
yolo train model=runs/exp/demo/weights/last.ckpt resume=True epochs=5 batch=2
```

项目内已备齐 17 份官方 Nano 权重和 7 份默认任务数据集。标准规格为 n、s、m、l、x。直接指定官方 .pt 文件会加载预训练参数，标准名称在本地缺失时尝试从 Ultralytics assets v8.4.0 下载。网络受限时将文件放入 weights/，或传入实际路径。使用 .yaml 可随机初始化。没有标准文件名的权重可指定 `model=yolo11n.yaml pretrained=/path/to/best.pt`。程序仅实现标准网络使用的 ZIP 存储及张量元数据子集，不执行 pickle 中的函数。

| 任务 | 官方模型系列 | 示例 | 官方 TASK2DATA 默认值 |
|---|---|---|---|
| 目标检测 | v8、11、26 | yolo detect train model=yolov8n.pt | coco8.yaml |
| 实例分割 | v8、11、26 | yolo segment train model=yolo11n-seg.pt | coco8-seg.yaml |
| 姿态估计 | v8、11、26 | yolo pose train model=yolo26n-pose.pt | coco8-pose.yaml |
| 旋转框 | v8、11、26 | yolo obb train model=yolo11n-obb.pt | dota8.yaml |
| 图像分类 | v8、11、26 | yolo classify train model=yolo26n-cls.pt | imagenet10 |
| 语义分割 | 26 | yolo semantic train model=yolo26n-sem.pt | cityscapes8.yaml |
| 单目深度 | 26 | yolo depth train model=yolo26n-depth.pt | depth8.yaml |

## 配置与产物

采用 `yolo [TASK] train|val key=value`，任务可由模型名推断。自定义数据集按 Ultralytics 目录布局提供 images、labels、masks 或 depth。分类提供含 train 和 val 类别子目录的数据集根目录。建议自定义 YAML 中写绝对 path。不会执行数据集 YAML 内的下载脚本。

- 训练配置包括 epochs、batch、imgsz、device、seed、fraction、freeze、patience、warmup_epochs、lr0、lrf、cos_lr、weight_decay、momentum、clip、nbs 和 accumulate。imgsz 为 32 的正整数倍，device 指定单卡编号。
- optimizer 支持 auto、SGD、MuSGD、Adam、AdamW。auto 选择 AdamW。amp 支持 True、False、fp16、bf16、fp32。混合精度使用低精度卷积矩阵输入与 FP32 累加，主参数、反向传播和优化器状态保留 FP32。
- augment、fliplr、hsv_h、hsv_s、hsv_v、mosaic、close_mosaic、mixup 控制增强。workers 调整 OpenCV 并行度。损失参数有 box、cls、dfl、pose、kobj、angle、rle、dlog、dgrad、dlam。
- 保存相关设置包括 project、name、exist_ok、save、save_period、ema、val、resume。也可用 cfg=实验配置.yaml 传入支持的键。未实现的参数会报错。
- 每次训练在 runs/任务名/实验名 下记录 args.yaml 和 results.csv，默认保存 weights/best.safetensors 与 weights/last.ckpt。前者是 FP32 权重，后者还保存优化器、EMA、轮次、步数、随机数状态和损失缩放。续训的 epochs 是总轮数，需要沿用原有优化器、冻结、EMA 和数据配置。输出格式由本项目读取，未实现 PyTorch .pt 写回。

## 代码结构

| 位置 | 职责 |
|---|---|
| src/core.hpp | 显存池、张量、逆序反向传播、rocBLAS 卷积、MIOpen 池化、HIP 算子 |
| src/registry.hpp、configs/models/ | 模型族、任务后缀、各代官方网络 YAML、宽度与深度配置 |
| src/model.hpp、modules.hpp、heads.hpp | 图构建、公共模块、任务头。YOLO26 检测相关任务含独立的 one-to-many 和 one-to-one 头 |
| src/data.hpp | 图像读取、标签几何变换、分割和深度真值 |
| src/loss.hpp、dense_losses.hpp、detection_loss.hpp、rle.hpp | 损失调度、密集预测、分配与回归、姿态 RealNVP |
| src/geometry.hpp、similarity.hpp、metrics.hpp | 框解码、相似度及导数、验证指标 |
| src/engine.hpp、optim.hpp | 训练、学习率、梯度累积与裁剪、EMA、早停、优化器 |
| src/pt.hpp、assets.hpp、checkpoint.hpp | 官方张量导入、权重下载、本地格式与续训 |
| src/cli.hpp、main.cpp | 命令行参数、GPU 初始化和错误处理 |

增加模型时在 registry.hpp 登记系列与任务，提供标准 YAML，按需要扩展模块和预测头。YOLO27 只注册了保留项，选择它会明确报错。

## 重新构建

在 Ubuntu 主机上安装 ROCm SDK、hipcc、rocBLAS、MIOpen、CMake、Ninja、libyaml-cpp-dev、libzip-dev、libopencv-imgproc-dev、libopencv-imgcodecs-dev。下载脚本还使用 curl 和 unzip。当前服务器通过 rocm-sdk path --root 定位已安装的 SDK，运行程序不链接 PyTorch 或 LibTorch。

```bash
cd /root/YoloTrain-ROCm
cmake -S . -B build_codex -G Ninja -DCMAKE_CXX_COMPILER="$(command -v hipcc)" -DGPU_ARCH=gfx1100 -DCMAKE_INSTALL_PREFIX="$PWD"
cmake --build build_codex --target yolo gradients
cmake --install build_codex
build_codex/gradients
bash tools/fetch.sh
bash tools/verify.sh runs/recheck
bash tools/scales.sh runs/rescale
```

按项目约定，验证后只清理本次创建的 build_codex。安装后的 bin/yolo 可独立运行。

## 验证口径及限制

- tools/verify.sh 对 17 个 Nano 模型使用对应官方 .pt 和默认任务数据集各验证 1 轮，分类 224，其余 640。ImageNet10 的 10 类分类层由本项目重建。tools/scales.sh 对其余四档标准规格使用对应 YAML 随机初始化，128 输入各训练验证 1 轮。
- 训练集与验证集规模都很小。指标用于检查端到端链路。这里没有复现 COCO、ImageNet、DOTA、Cityscapes 或 NYU 全量基准。日志里 used_MiB 代表采样时的设备总占用。
- 这是独立实现，支持训练和验证命令的常用参数。缩放增强、标签分配、优化器配方、损失归一化、后处理和指标聚合与上游有差异。AP 在本项目中按最高分类分数、逐类别匹配及 101 点插值计算。不能将其与官方精度表直接比较。
- 目前未实现多卡训练、predict、export、track 等模式。标准 YAML 解析器限于上述模型用到的层。输出的 .safetensors 包含本项目需要的元数据。未对任意第三方网络、任意 pickle 文件或自定义算子做兼容承诺。

## 上游来源

模型和数据 YAML 取自 [Ultralytics](https://github.com/ultralytics/ultralytics) 8.4.259 发布包。默认数据映射见该包 ultralytics/cfg/__init__.py 中的 TASK2DATA。训练权重和样例集来自 [ultralytics/assets](https://github.com/ultralytics/assets/releases)。随项目保留上游版权标识和 AGPL-3.0 LICENSE。
