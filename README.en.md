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

Both platforms require C++20, CMake 3.20+, Ninja, HIP, rocBLAS, MIOpen, OpenCV (core, imgproc, imgcodecs, geometry), yaml-cpp, libzip and libcurl. The trainer uses libcurl for official weight downloads. Override the default `gfx1100` target with `-DGPU_ARCH=...`.

### Dependency versions

Windows and Linux share [dependencies.lock.json](dependencies.lock.json), based on the Windows development packages. CMake checks the SDK and seven components using installed headers or package metadata and stops on missing or mismatched versions. Update the lock and both environments together. Use a fresh build directory after changing prefixes.

To check versions without compiling, substitute your SDK and library prefixes below.

```sh
cmake "-DROCM_ROOT=/path/to/rocm" "-DYOLO_CPP_ROOT=/path/to/cpp" -P cmake/DependencyVersions.cmake
```

### Linux

Install the locked ROCm SDK with hipcc, rocBLAS and MIOpen. Discovery checks `/opt/rocm-<version>`, then `rocm-sdk path --root` and `/opt/rocm`. Override with `-DROCM_ROOT=...`. The C++ libraries share one prefix selected from `../YoloROCmPulse-deps/linux-x64/cpp`, the active Conda environment or `/usr`. Override with `-DYOLO_CPP_ROOT=...`.

To create a new Conda environment, export its package versions from the shared lock. For Windows, use the same spec with the environment prefix `../YoloROCmPulse-deps/windows-x64/cpp`. Windows libraries are in the environment's `Library` subdirectory.

```bash
cmake "-DYOLO_CONDA_SPEC=build-linux/conda-spec.txt" -P cmake/DependencyVersions.cmake
conda create --override-channels -c conda-forge -p ../YoloROCmPulse-deps/linux-x64/cpp --file build-linux/conda-spec.txt
```

```bash
cmake --preset linux
cmake --build --preset linux
ctest --preset linux
cmake --install build-linux
./bin/yolo checks
```

### Windows x64

Use an x64 VS 2022 Developer PowerShell with Desktop development with C++, the Windows SDK and Ninja. Use AMD Clang with a matching ROCm distribution that includes MIOpen. The regular HIP SDK alone may lack MIOpen.

By default the build looks for `rocm-sdk` and `cpp/Library` under `../YoloROCmPulse-deps/windows-x64`. Set `-DYOLO_WINDOWS_DEPS=...` or override the two prefixes separately with `-DROCM_ROOT=...` and `-DYOLO_CPP_ROOT=...`. Use a fresh build directory or clear the CMake cache when switching SDKs.

```powershell
cmake --preset windows
. .\build-windows\WindowsEnvironment.ps1
cmake --build --preset windows
ctest --preset windows
cmake --install build-windows
.\bin\yolo.exe checks
```

Load the generated `WindowsEnvironment.ps1` in each new terminal to set process-local DLL and GPU library paths. Both presets install to the project's `bin` directory. CTest covers the platform and path helpers. Build and run the separate `gradients` target for GPU checks.

### Module boundaries

- `src/platform/Platform.hpp` declares the OS interface. CMake selects one implementation and its toolchain settings from `cmake/Linux.cmake` or `cmake/Windows.cmake`.
- `src/common` handles arguments and UTF-8 paths. `src/io` handles files, weights and downloads. Both systems share `src/data`, `src/model` and `src/train`.
- `src/core` contains tensors and the computation graph. `cmake/backends` selects the GPU implementation. The current backend is ROCm in `src/core/backends/rocm`.

## Scope and sources

Single GPU training. Outputs `best.safetensors` and `last.ckpt`. Losses, augmentation and metric calculation differ from Ultralytics. Model and dataset configurations come from [Ultralytics](https://github.com/ultralytics/ultralytics), and weights from [Ultralytics Assets](https://github.com/ultralytics/assets). See [LICENSE](LICENSE).
