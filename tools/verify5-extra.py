#!/usr/bin/env python3
"""Prepare and validate official ImageNet and Cityscapes archives when supplied."""
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
data = root / "datasets"
downloads = data / "downloads"
downloads.mkdir(parents=True, exist_ok=True)

def archive(key, name):
    target = downloads / name
    source = os.environ.get(key)
    if target.is_file():
        return target
    if not source:
        raise RuntimeError(f"需要授权文件或设置 {key}")
    if Path(source).is_file():
        return Path(source)
    if not source.startswith("https://"):
        raise RuntimeError(f"{key} 必须是本地文件或 HTTPS 地址")
    temp = target.with_suffix(target.suffix + ".part")
    subprocess.run(["curl", "-fLsS", "--retry", "5", "--retry-all-errors",
                    "--connect-timeout", "20", "-C", "-", source, "-o", str(temp)], check=True)
    temp.replace(target)
    return target

def unzip(src, dest):
    with zipfile.ZipFile(src) as z:
        if z.testzip():
            raise RuntimeError("ZIP 校验失败")
        for entry in z.infolist():
            if not (dest / entry.filename).resolve().is_relative_to(dest.resolve()):
                raise RuntimeError("非法 ZIP 路径")
        z.extractall(dest)

def count(path, suffix):
    return sum(1 for p in path.rglob("*" + suffix) if p.is_file()) if path.is_dir() else 0

def city():
    out = data / "cityscapes"
    if not (out / "leftImg8bit").is_dir() or not (out / "gtFine").is_dir():
        images = archive("CITYSCAPES_IMAGES", "leftImg8bit_trainvaltest.zip")
        labels = archive("CITYSCAPES_LABELS", "gtFine_trainvaltest.zip")
        out.mkdir(exist_ok=True)
        unzip(images, out)
        unzip(labels, out)
    if count(out / "leftImg8bit/train", "_leftImg8bit.png") != 2975 or count(out / "leftImg8bit/val", "_leftImg8bit.png") != 500:
        raise RuntimeError("Cityscapes 图像数量不匹配")
    for split in ("train", "val"):
        for src in (out / "leftImg8bit" / split).rglob("*_leftImg8bit.png"):
            stem = src.name.removesuffix("_leftImg8bit.png")
            label = out / "gtFine" / split / src.parent.name / (stem + "_gtFine_labelIds.png")
            if not label.is_file():
                raise RuntimeError(f"缺少标签 {label}")
            for sub, target in (("images", src), ("masks", label)):
                dst = out / sub / split / (stem + "_leftImg8bit.png")
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    dst.symlink_to(target.resolve())

def imagenet():
    out = data / "imagenet"
    def valid():
        for split, total in (("train", 1281167), ("val", 50000)):
            folder = out / split
            if not folder.is_dir() or len([p for p in folder.iterdir() if p.is_dir()]) != 1000:
                return False
            if count(folder, ".JPEG") != total:
                return False
        return True
    if valid():
        return
    train = archive("IMAGENET_TRAIN", "ILSVRC2012_img_train.tar")
    val = archive("IMAGENET_VAL", "ILSVRC2012_img_val.tar")
    dev = archive("IMAGENET_DEVKIT", "ILSVRC2012_devkit_t12.tar.gz")
    # Official devkit supplies the validation image-to-class mapping.
    from scipy.io import loadmat
    import io
    with tarfile.open(dev) as t:
        meta = next(m for m in t.getmembers() if m.name.endswith("/data/meta.mat"))
        gt = next(m for m in t.getmembers() if m.name.endswith("/data/ILSVRC2012_validation_ground_truth.txt"))
        synsets = loadmat(io.BytesIO(t.extractfile(meta).read()), squeeze_me=True, struct_as_record=False)["synsets"]
        ids = {int(s.ILSVRC2012_ID): str(s.WNID) for s in synsets if int(s.num_children) == 0}
        labels = [int(x) for x in t.extractfile(gt).read().split()]
    if len(ids) != 1000 or len(labels) != 50000:
        raise RuntimeError("ImageNet devkit 不匹配")
    (out / "train").mkdir(parents=True, exist_ok=True)
    with tarfile.open(train) as t:
        for m in t:
            name = Path(m.name).name
            if not m.isfile() or not name.endswith(".tar") or name[:-4] not in ids.values():
                raise RuntimeError("ImageNet train 归档结构错误")
            dest = out / "train" / name[:-4]
            if dest.is_dir() and len(list(dest.glob("*.JPEG"))) == 1250:
                continue
            dest.mkdir(exist_ok=True)
            with tarfile.open(fileobj=t.extractfile(m), mode="r|") as inner:
                for f in inner:
                    if f.isfile() and Path(f.name).name.endswith(".JPEG"):
                        with (dest / Path(f.name).name).open("wb") as w:
                            shutil.copyfileobj(inner.extractfile(f), w)
    with tarfile.open(val) as t:
        for m in t:
            if not m.isfile():
                continue
            name = Path(m.name).name
            index = int(name.split("_")[-1].split(".")[0]) - 1
            dest = out / "val" / ids[labels[index]]
            dest.mkdir(parents=True, exist_ok=True)
            with (dest / name).open("wb") as w:
                shutil.copyfileobj(t.extractfile(m), w)
    if not valid():
        raise RuntimeError("ImageNet 样本数量不匹配")

try:
    {"cityscapes": city, "imagenet": imagenet}[sys.argv[1]]()
except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError,
        zipfile.BadZipFile, tarfile.TarError) as e:
    print(str(e), file=sys.stderr)
    sys.exit(1)
