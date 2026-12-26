# 五轮全量训练验证

每组从官方权重开始，最多执行五轮，关闭早停。结果写入 runs/verify5，旧训练结果保留在 runs/full。验证使用完整验证集，并记录初始权重基线。运行 bash tools/verify5-status.sh 查看状态。

后台入口为 bash tools/verify5-start.sh。数据准备复用 tools/full-data.sh，权重由 tools/verify5-weights.sh 下载。缺失的 ImageNet 和 Cityscapes 需要获得官方授权后提供归档文件。脚本会周期性检查 datasets/downloads 中的文件，也支持通过环境变量指定本地文件或授权 HTTPS 地址。

ImageNet 使用 IMAGENET_TRAIN、IMAGENET_VAL、IMAGENET_DEVKIT，默认归档名分别为 ILSVRC2012_img_train.tar、ILSVRC2012_img_val.tar、ILSVRC2012_devkit_t12.tar.gz。解析官方 devkit 需要 Python scipy。

Cityscapes 使用 CITYSCAPES_IMAGES、CITYSCAPES_LABELS，默认归档名为 leftImg8bit_trainvaltest.zip、gtFine_trainvaltest.zip。也支持已解压的官方目录结构。

已运行的后台进程不会继承后续终端设置的环境变量。可将授权归档放到 datasets/downloads，或停止并以相应环境变量重新启动数据准备脚本。请勿将账号密码写入 Git。
