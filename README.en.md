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

Training prefetches one batch on the CPU while the GPU processes the current batch. The first batch is prepared synchronously. Set `prefetch=False` to disable background preparation.

### Training throughput

Training enables `prefetch`, `cache_labels`, `hsv_lut`, `uint8_input`, `async_upload`, `batched_gemm`, `parallel_tal`, `parallel_bn`, `split_k`, `grouped_split_k`, `cache_weights`, `direct_grad`, `conv3x3`, `spatial3x3` and `reuse_workspace` by default. `hip_graph`, `miopen_conv` and diagnostics are off. Mixed backward and the Split-K budget depend on the training configuration below. Disabling byte input also disables asynchronous uploads. Disabling `conv3x3` disables `spatial3x3`. CLI and `cfg` overrides are reflected in `args.yaml` or `resume.yaml`. Standalone validation keeps its existing defaults.

`loader_workers=8` creates a persistent pool to read, decode and augment images within a training batch. Set it to 0 to disable the pool. The pool is capped by the batch size and training set size. `workers` defaults to 8 for OpenCV. The training batch size still defaults to 16. Augmentation parameters are drawn in sample order and annotations are merged in that order.

`cache_labels=True` caches parsed training annotations in memory for detection, instance segmentation, pose and oriented boxes. Missing files are cached as empty annotations. Restart training after editing label files.

Parallel TAL covers detection, instance segmentation, pose and oriented boxes. YOLO26 segmentation reranks 21 or 30 candidates using mask IoU. Pose retains its keypoint scoring and scale gates. Set `parallel_tal=False` to compare against serial matching.

Use `tools/train-speed.ps1 -Compare pipeline -Images 128 -Batch 4 -LoaderWorkers 4 -Repeat 2` to benchmark prefetch and batched GEMM, then add parallel loading, label caching and parallel TAL in turn. Use `-CheckData` to compare augmented inputs or `-ProfileStages` to inspect stage times in separate diagnostic runs.

For large feature maps, `parallel_bn=True` distributes training BatchNorm reductions across blocks and `split_k=True` partitions the spatial reduction for convolution weight gradients. With FP16 or BF16, `amp_backward=True` reuses packed inputs and weights for backward GEMMs with FP32 accumulation. This can save memory but may reduce throughput. Parallel BatchNorm and Split-K are enabled by default. Mixed backward defaults to off outside the tuned configuration.

Use `tools/train-speed.ps1 -Compare split -Images 128 -Batch 4 -Repeat 2` to add the three options in sequence to the fully enabled data pipeline. `-Compare gpu` tests parallel BatchNorm and mixed backward separately and together. Compare optimizer steps, overflows and loss alongside throughput.

### Larger COCO benchmarks

Use `tools/train-speed.ps1 -Compare tune -Images 5000 -Epochs 1 -SkipEpochs 0 -LoaderWorkers 8` to sweep batch sizes, then compare loader counts at the fastest size. The script checks for missing or duplicate images. See `tuning.csv` for raw results. The script ranks settings by median throughput in `ranking.csv`, excluding settings with skipped updates, kernel fallbacks or inconsistent step counts across repeats. AMP retries count toward elapsed time and appear in `Retries`. Only skipped updates count toward `Overflows`. Batch size affects optimizer step counts and normalization statistics.

At a fixed batch size, `-Compare stages` starts with the parallel BN and split-K configuration. The next group enables HSV lookup tables (`hsv_lut`), byte images with GPU normalization (`uint8_input`), and reuse of packed weights during gradient accumulation (`cache_weights`). The third group adds double-buffered pinned uploads (`async_upload`), direct writes to private Conv–BN intermediate gradients (`direct_grad`), and specialized 3×3 expansion and gradient kernels (`conv3x3`). The last group adds HIP graph replay for gradient norm reductions (`hip_graph`).

Use `-Compare native` to test MIOpen 3×3 convolution plans at the third group's settings. `miopen_conv` uses native FP32 backward convolutions with the existing AMP forward path, or native forward and backward in FP32 training. Mixed backward takes precedence. Inspect `NativeFallbacks` for unavailable plans. For separate diagnostics, `-LayerInterval 100` (`profile_layers=100`) samples convolution and BatchNorm forward/backward times in `layers.csv`. Each sampled batch adds one synchronization.

Use `-Compare hotspots` to start from the third group, enable `reuse_workspace`, then add `spatial3x3`. The first option increases convolution scratch space from 64 to 144 MiB and reuses it for packed forward inputs during FP32 backward training. Inputs needed for mixed backward or exceeding the workspace capacity keep private storage. The second option converts each source pixel once for stride-one 3×3 convolutions and unrolls the matching gradient gather.

Use `-Compare weightgrad -SplitKBudget 64` to compare the spatial configuration with grouped weight gradients, then add a limit on partial matrices. Turning off either `split_k` or `batched_gemm` disables `grouped_split_k`. Grouping batches images and spatial slices in one rocBLAS call per tile when supported. Check `GroupedFallbacks` for unsupported calls. When Split-K is enabled, a positive `split_k_budget` caps the number of partial matrices across a tile, retaining at least one per image. Zero leaves the original slicing unchanged. Changing the slice count can affect floating-point rounding.

Use `-Compare features -Repeat 2` to compare grouped Split-K against three opt-in changes and their combination, reversing the order on the second pass. `gather_upsample` sums the four gradients for each 2× nearest-neighbor input without atomics. `compact_c2f` sends the intact projection to concatenation and only slices the bottleneck input. `share_head_cols` shares the first convolution's expanded and packed inputs across the two YOLOv8 detection branches during training. Native MIOpen convolutions keep independent inputs.

Use `-Compare phase2 -Repeat 2` for grouped Split-K, each of the four changes below, the two transfer options together, and all four together. Compare end-to-end throughput and check the validation results separately. The reduction order can change floating-point rounding.

- `async_gt=True` stages object annotations in two pinned buffers before the forward pass. The loss waits for the upload. Empty object lists, dense targets and mask uploads retain their existing behavior.
- `defer_loss=True` reads batch losses and positive counts with the optimizer norm, checking each loss before updating weights. Progress logging and the 64-batch queue limit also flush pending results. Validation remains synchronous.
- `wave_bn=True` reduces BatchNorm statistics and gradients in groups of 32 lanes during training.
- `direct_dx3x3=True` computes FP32 input gradients directly for dense 3×3 stride-one convolutions with at least 4096 spatial positions. Both channel counts must be at most 80, with input channels divisible by 16 and output channels by 8. Weight gradients are unchanged.

### gfx1100 FP16 training

With batched GEMM and batch size above one, gfx1100 builds use `wave_forward` by default. At 640 with MIOpen convolutions disabled, all 12 Nano models in the YOLOv8, YOLO11 and YOLO26 detection, instance segmentation, pose and oriented box families also enable `amp_backward`, `wave_dw`, `wave_dx`, the four changes above, `fused_bn`, `padded3x3`, `wave_stride2`, `small_dx` and `transpose_dx`. The common Split-K budget is 64 in this configuration and 0 otherwise. Explicit CLI and saved configuration settings take precedence. Set `amp_backward=False` to keep FP32 backward or `wave_forward=False` to disable automatic selection of the tuned configuration.

On the AMD Radeon PRO W7900D (`gfx1100`), training at `batch=8` with the above FP16, 640 and WMMA forward and backward settings also applies the following defaults. No tuning cache is required. For example, run `yolo train model=yolo11n.pt data=coco.yaml batch=8 imgsz=640 amp=fp16`. YOLOv8n detection, segmentation and pose keep the common settings.

| Model | Additional defaults |
|---|---|
| YOLO11n, YOLO11n-seg | `batch_attention=True compact_c3k2=True` |
| YOLO26n | `batch_attention=True loader_workers=4` |
| YOLO26n-seg | `batch_attention=True` |
| YOLO11n-pose | `batch_attention=True split_k_budget=128` |
| YOLO26n-pose | `batch_attention=True packed_rle=True` |
| YOLOv8n-obb, YOLO11n-obb | `obb_tiles_mib=1024` |
| YOLO26n-obb | `obb_tiles_mib=1024 batch_attention=True` |

Use `nano_defaults=False` to skip this table while keeping common optimizations and explicit options. The OBB tile cache uses up to 1 GiB of host RAM on demand. Set `obb_tiles_mib=0` to disable it.

The [12-model W7900D benchmark](reports/nano-speed-w7900d.md) tested these settings explicitly. Compared with the common optimizations, throughput improved by 3.65%–12.36% for six detection, segmentation and pose models and by 71.67%–72.71% for all three OBB models. The other three models ran only the common configuration. Each run used 5,000 images for detection, segmentation and pose, or 1,411 images for OBB.

With FP16 backward, detection and instance segmentation start at a loss scale of 16384 and cap it there. Pose starts at 8192. On FP16 gradient overflow, the trainer halves the scale and retries the whole accumulation window with the same augmentations. BatchNorm running statistics update once. Nonfinite gradients at scale 1 trigger the existing recovery procedure. The scale can double up to its limit after 2000 consecutive successful updates. Resume restores the scale up to the current limit and the growth counter, which defaults to zero for older checkpoints.

WMMA uses FP16 operands with FP32 accumulation for forward and both gradients. Unsupported shapes keep the original GEMM path. The padded input replaces nine shifted activation planes for eligible 3x3 convolutions. Direct input gradients support stride one and even-sized stride two inputs, subject to alignment and `dx_max_channels` (default 80). The `small_dx` option extends direct stride-one input gradients to 40x40 maps. Other small maps can transpose weights before multiplying. Fused BN combines partial reduction and normalization. Floating-point results can change.

`cache_images_mib` bounds the RAM used for decoded training images and defaults to 0. Training validation prefetch follows `prefetch`. For standalone validation, pass `val_prefetch=True loader_workers=8` to overlap loading and inference.

Run `.\tools\train-speed.ps1 -Compare optimized -Images 5000 -Batch 8 -Epochs 1 -SkipEpochs 0 -Repeat 2` to compare grouped Split-K and current defaults in both orders. Use `-Compare wmma` for individual stages and `-CheckData` separately to compare input fingerprints.

### Profiling and tuning the 12 Nano models

Load the selected build's ROCm environment. The script expects local weights, COCO, COCO Keypoints and DOTA v1. Restrict runs with `--models yolo26n-pose yolo11n-obb` or omit the list to run all 12 models.

```powershell
. .\build-windows-rocm-10.2.0\WindowsEnvironment.ps1
py tools/nano-speed.py profile --images 512
py tools/nano-speed.py tune --images 512 --repeat 2
py tools/nano-speed.py profile --images 512 --cached
py tools/nano-speed.py compare --images 512 --repeat 3
```

`profiles.csv` summarizes loader work, GPU stages and hot layers. Worker times overlap. Mask ranking is included in TAL. Mask loss and RLE forward are included in total loss. Sampled `layers.csv` reports convolution dispatch, WMMA coverage and logical buffer sizes. Shared buffers may appear more than once.

Plain `profile` follows training defaults. The `tune`, `compare` and `profile --cached` modes and accepted configuration files set `nano_defaults=False` to isolate the common baseline and reproduce each candidate without extra automatic settings.

Tuning warms the file cache with a baseline run before testing the OBB tile cache and reverse gradient, packed pose RLE, asynchronous mask uploads, batched or tiled attention, compact C3k2, loader and kernel options. The script checks input fingerprints, completed updates and training statistics, then alternates baseline and candidate runs without profiling. Skipped updates, kernel fallbacks and statistic mismatches are excluded. Recovered overflow retries remain in elapsed training time and are recorded separately. It saves a candidate only if every pair improves and the median throughput gain reaches 2%. Otherwise it saves an empty mapping.

Both `tune` and `compare` report median throughput for each configuration in `summary.csv`. With no candidate they still time the baseline and report `baseline_only` with a blank gain. Failed runs include a reason. Only accepted rows provide a `cfg` path for use as `cfg=<path>` in training. Cache identity includes GPU, executable, model, training options and sample manifest. Re-tune after changing these. Validate accuracy separately.

## Full dataset validation

Each run uses up to 5 epochs and stops when the metric reaches the initial weight baseline minus 3 percentage points. Below are the 12-run Nano regression results on ROCm 10.2.0 (completed 2026-12-31, W7900D); see [verify-n-results-10.2.0.md](reports/verify-n-results-10.2.0.md) for the per-model comparison against the 7.2.1 baseline. In the Gap column each block is about 1 percentage point: █ below baseline, ░ above baseline.

<!-- results:start -->

| Model | Task | Dataset | Epochs | mAP | Baseline | Δ (pp) | Gap | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | :--- | --- |
| yolov8n | Detection | COCO2017 | 1 | 34.52% | 36.30% | -1.78 | ██ | Threshold reached |
| yolo11n | Detection | COCO2017 | 1 | 36.13% | 38.33% | -2.20 | ██ | Threshold reached |
| yolo26n | Detection | COCO2017 | 1 | 37.92% | 38.92% | -1.01 | █ | Threshold reached |
| yolov8n-seg | Instance segmentation | COCO2017 | 1 | 27.72% | 28.18% | -0.46 | █ | Threshold reached |
| yolo11n-seg | Instance segmentation | COCO2017 | 1 | 29.21% | 29.88% | -0.67 | █ | Threshold reached |
| yolo26n-seg | Instance segmentation | COCO2017 | 1 | 31.31% | 30.40% | +0.90 | ░ | Threshold reached |
| yolov8n-pose | Pose | COCO Keypoints | 1 | 48.60% | 50.51% | -1.91 | ██ | Threshold reached |
| yolo11n-pose | Pose | COCO Keypoints | 1 | 47.88% | 50.24% | -2.35 | ██ | Threshold reached |
| yolo26n-pose | Pose | COCO Keypoints | 1 | 58.09% | 56.76% | +1.32 | ░ | Threshold reached |
| yolov8n-obb | Oriented boxes | DOTA v1.0 | 2 | 30.44% | 33.40% | -2.96 | ███ | Threshold reached |
| yolo11n-obb | Oriented boxes | DOTA v1.0 | 2 | 31.16% | 33.96% | -2.80 | ███ | Threshold reached |
| yolo26n-obb | Oriented boxes | DOTA v1.0 | 5 | 29.66% | 33.77% | -4.11 | ████ | Finished below threshold |

<!-- results:end -->

## Build

Both platforms require C++20, CMake 3.20+, Ninja, HIP, rocBLAS, MIOpen, OpenCV (core, imgproc, imgcodecs, geometry), yaml-cpp, libzip and libcurl. The trainer uses libcurl for official weight downloads. Override the default `gfx1100` target with `-DGPU_ARCH=...`.

### Dependency versions

Windows and Linux share [dependencies.lock.json](dependencies.lock.json), based on the Windows development packages. CMake checks the SDK and seven components using installed headers or package metadata and stops on missing or mismatched versions. Update the lock and both environments together. Use a fresh build directory after changing prefixes.

To check versions without compiling, substitute your SDK and library prefixes below.

```sh
cmake "-DROCM_ROOT=/path/to/rocm" "-DYOLO_CPP_ROOT=/path/to/cpp" -P cmake/DependencyVersions.cmake
```

### Current version status (verified on Windows)

Locked versions: rocm 10.2.0 / hip 7.17.26434 / rocblas 5.8.0 / miopen 3.6.2 (OpenCV 5.1.0, yaml-cpp 0.8.0, libzip 1.12.1 and libcurl 8.24.0 unchanged). The Windows SDK lives in `YoloROCmPulse-deps/windows-x64/rocm-sdk-10.2.0`, unpacked from the TheRock package `therock-dist-windows-gfx110X-all-10.2.0.tar.gz` (SHA-256 `C83ED503…58E1`). Verified on an AMD Radeon PRO W7900D (gfx1100) with driver 32.0.31036.5004 (HIP runtime 10.0.3686): gradients 8/8, training losses for all three precisions match the 7.2.1 baseline exactly, val/resume succeed, memory use -24 MiB, CTest passes. The full 12-run Nano regression is complete: 11 runs stopped early after reaching baseline minus 3 percentage points, and yolo26n-obb finished all 5 epochs below the threshold (-4.11pp, same as 7.2.1). Compared with the 7.2.1 baseline, the largest per-model delta shift is 0.37pp (yolov8n-pose) and all others are ≤0.16pp, so the regression passes; see [verify-n-results-10.2.0.md](reports/verify-n-results-10.2.0.md). Linux is unverified (no matching SDK), so only the Windows status is recorded. See `runs/rocm-10.2.0/ACCEPTANCE-10.2.0.md` for acceptance details.

Known issues:

- The driver's System32 copy of `amdhip64_7.dll` (10.0.3679) shadows the SDK version (10.0.3686) and triggers rocBLAS `hipErrorInvalidDeviceFunction:98`. Workaround: copy the SDK `amdhip64_7.dll` into the executable directory (the application directory wins). The default `cmake --install` does not do this automatically; run the same copy into `bin` as shown in the Windows x64 section. `tools/verify-n-train-win.ps1` verifies it before the queue starts: on mismatch it attempts replacement, and stops only if replacement or the final verification fails.
- A fixed +10s GPU initialization cost is incurred per process.
- hipBLASLt 1.5.0 now uses per-architecture sub-directories; the environment script explicitly clears `HIPBLASLT_TENSILE_LIBPATH` (including values inherited from older sessions). The library locates its own `library` directory and appends the architecture sub-directory.

Rollback: the old SDK `windows-x64/rocm-sdk` and old build `build-windows` are kept. Rolling back requires restoring `dependencies.lock.json` and `cmake/Windows.cmake`, then reinstalling from the old build. Note that an app-directory `amdhip64_7.dll` from 10.2.0 left in `bin` is not updated by reinstalling the old `yolo.exe`: restore the matching old SDK (7.2.1) `amdhip64_7.dll`, or run from a separate clean old directory.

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

By default the build looks for `rocm-sdk-<version>` (currently `rocm-sdk-10.2.0`) and `cpp/Library` under `../YoloROCmPulse-deps/windows-x64`. Set `-DYOLO_WINDOWS_DEPS=...` or override the two prefixes separately with `-DROCM_ROOT=...` and `-DYOLO_CPP_ROOT=...`. Use a fresh build directory or clear the CMake cache when switching SDKs.

```powershell
cmake --preset windows
. .\build-windows\WindowsEnvironment.ps1
cmake --build --preset windows
ctest --preset windows
cmake --install build-windows
Copy-Item "$env:HIP_PATH\bin\amdhip64_7.dll" .\bin\ -Force
.\bin\yolo.exe checks
```

The `Copy-Item` line is the required workaround for the shadowing driver `amdhip64_7.dll` (see Known issues); a clean clone on driver 32.0.31036.5004 must run it. The source uses `$env:HIP_PATH` set by the loaded environment script, so it also works with a custom `-DROCM_ROOT`.

Load the generated `WindowsEnvironment.ps1` in each new terminal to set process-local DLL and GPU library paths. Both presets install to the project's `bin` directory. CTest covers the platform and path helpers. Build and run the separate `gradients` target for GPU checks.

### Module boundaries

- `src/platform/Platform.hpp` declares the OS interface. CMake selects one implementation and its toolchain settings from `cmake/Linux.cmake` or `cmake/Windows.cmake`.
- `src/common` handles arguments and UTF-8 paths. `src/io` handles files, weights and downloads. Both systems share `src/data`, `src/model` and `src/train`.
- `src/core` contains tensors and the computation graph. `cmake/backends` selects the GPU implementation. The current backend is ROCm in `src/core/backends/rocm`.

## Scope and sources

Single GPU training. Outputs `best.safetensors` and `last.ckpt`. Losses, augmentation and metric calculation differ from Ultralytics. Model and dataset configurations come from [Ultralytics](https://github.com/ultralytics/ultralytics), and weights from [Ultralytics Assets](https://github.com/ultralytics/assets). See [LICENSE](LICENSE).
