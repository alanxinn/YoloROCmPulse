"""Profile, tune and compare the four Nano training tasks on a single GPU."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {"": "detect", "-seg": "segment", "-pose": "pose", "-obb": "obb"}
MODELS = {base + suffix: task for suffix, task in TASKS.items()
          for base in ("yolov8n", "yolo11n", "yolo26n")}
COMMON = ("epochs=1 seed=42 amp=fp16 optimizer=AdamW lr0=0.0001 augment=True "
          "mosaic=1 mixup=0 close_mosaic=0 save=False val=False workers=8").split()


def dataset(task, count, out):
    name = {"pose": "coco-pose", "obb": "DOTAv1"}.get(task, "coco")
    base = ROOT / "datasets" / name
    if task == "obb":
        images = sorted(p for p in (base / "images/train").rglob("*")
                        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"})[:count]
    else:
        manifest = (base / "train2017.txt").read_text(encoding="utf-8-sig")
        images = [base / line.strip() for line in manifest.splitlines() if line.strip()][:count]
    if not images or len(set(images)) != len(images) or any(not p.is_file() for p in images):
        raise ValueError(f"Missing or duplicate images in {base}")
    if task != "obb" and len(images) != count:
        raise ValueError(f"Only {len(images)} images in {base}")
    path = out / (name + ".txt")
    path.write_text("".join(p.as_posix() + "\n" for p in images), encoding="utf-8")
    cfg = (ROOT / "configs/datasets" / (name + ".yaml")).read_text(encoding="utf-8").split("download:")[0]
    for key, val in (("path", base), ("train", path), ("val", path)):
        cfg = re.sub(rf"^{key}:.*$", f"{key}: {json.dumps(val.as_posix())}", cfg, flags=re.M)
    yaml = path.with_suffix(".yaml")
    yaml.write_text(cfg, encoding="utf-8")
    return yaml, len(images), hashlib.sha256(path.read_bytes()).hexdigest()


def candidates(model, batch, tile_budget):
    # Each group competes against the best accepted combination so far.
    if model.endswith("-obb") and tile_budget:
        yield "tiles", [dict(obb_tiles_mib=tile_budget)]
    if model.endswith("-obb"):
        yield "obb", [dict(obb_grad=True)]
    if model.endswith("-seg"):
        yield "masks", [dict(async_gt=True, async_masks=True)]
    if model == "yolo26n-pose":
        yield "rle", [dict(packed_rle=True)]
    if not model.startswith("yolov8"):
        yield "attention", [dict(batch_attention=True), dict(batch_attention=True, attention_tile=128)]
        yield "c3k2", [dict(compact_c3k2=True)]
    yield "loader", [dict(loader_workers=n) for n in (4, 8, 12, 16) if n <= batch and n != 8]
    yield "wave", [dict(wave_tile=n) for n in (16, 32)]
    yield "split", [dict(split_k_budget=n) for n in (32, 128)]
    yield "conv", [dict(padded3x3=False), dict(small_dx=False)]
    yield "bn", [dict(fused_bn=False), dict(fused_bn=False, wave_bn=False)]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def append(path, record):
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(record))
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(record)


def profile(out, model, folder):
    stats, = read_csv(folder / "profile.csv")
    layers = read_csv(folder / "layers.csv")
    costs = defaultdict(float)
    conv = wave = 0
    for row in layers:
        costs[row["name"]] += float(row["forward_ms"]) + float(row["backward_ms"])
        if row["kind"] == "conv":
            conv += 1
            wave += row["forward_path"].startswith("wmma")
    top = sorted(costs, key=costs.get, reverse=True)[:5]
    totals = {key: sum(int(r[key]) for r in layers)
              for key in ("dw_images", "wmma_dw_images", "dx_images", "wmma_dx_images", "column_bytes")}
    peak = max((int(r["scratch_bytes"]) for r in layers), default=0)
    append(out / "profiles.csv", dict(model=model, **stats, wmma_conv_count=wave,
                                     sampled_conv_count=conv, **totals, max_scratch_bytes=peak,
                                     hotspots=" | ".join(top)))


def compatible(ref, current):
    return (ref["steps"] == current["steps"] and
            math.isclose(ref["loss"], current["loss"], rel_tol=.01, abs_tol=.001) and
            math.isclose(ref["grad"], current["grad"], rel_tol=.10, abs_tol=.001) and
            math.isclose(ref["positives"], current["positives"], rel_tol=.02, abs_tol=1))


def summarize(out, model, status, *, base=(), trial=(), gain=None, candidate=None, cfg="", reason=""):
    append(out / "summary.csv", dict(
        model=model, paired_gain_pct=gain, accepted=status == "accepted",
        candidate=json.dumps(candidate or {}), cfg=cfg, status=status,
        base_ips=statistics.median(base) if base else None,
        candidate_ips=statistics.median(trial) if trial else None, reason=reason))


def benchmark(args, exe, out, model, data):
    yaml, count, manifest = data
    task = MODELS[model]
    weight = ROOT / "weights" / (model + ".pt")
    if not weight.is_file():
        raise FileNotFoundError(weight)
    fixed = COMMON + [f"batch={args.batch}", f"imgsz={args.side}", f"device={args.device}"]
    # Uncached profiling follows normal training. Isolate both arms of a
    # tuning comparison from the built-in per-model settings.
    if args.mode != "profile" or args.cached:
        fixed.append("nano_defaults=False")
    batches = math.ceil(count / args.batch)
    expected = math.ceil(batches / max(1, round(64 / args.batch)))

    def run(label, opts, sampling=False, check=False):
        name = model + "-" + label
        folder = out / name
        cmd = [str(exe), task, "train", f"model={weight}", f"data={yaml}", f"project={out}", f"name={name}",
               *fixed, f"profile={sampling}", f"profile_layers={args.interval if sampling else 0}",
               f"check_data={check}", *(f"{key}={value}" for key, value in opts.items())]
        log = out / (name + ".log")
        print(name, opts, flush=True)
        with log.open("wb") as f:
            code = subprocess.call(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        text = log.read_text(encoding="utf-8", errors="replace")
        if code or f"train={count} " not in text or f"images={count}/{count}" not in text:
            raise RuntimeError(f"Training failed or incomplete. See {log}")
        row, = read_csv(folder / "results.csv")
        vals = dict(steps=int(row["steps"]), seconds=float(row["seconds"]), loss=float(row["train_loss"]),
                    grad=float(row["grad_norm"]), positives=int(row["positives"]),
                    retries=text.count("AMP overflow, retrying"),
                    overflows=text.count("AMP overflow, step skipped"))
        if not all(map(math.isfinite, vals.values())) or vals["seconds"] <= 0:
            raise ValueError(f"Invalid results in {folder}")
        vals["ips"] = count / vals["seconds"]
        append(out / "runs.csv", dict(model=model, case=label, images=count, **vals, options=json.dumps(opts)))
        if vals["overflows"] or vals["steps"] != expected or "fallback" in text.lower():
            raise RuntimeError(f"AMP overflows={vals['overflows']}, updates={vals['steps']}/{expected}, "
                               f"fallback={'fallback' in text.lower()}. See {log}")
        if sampling:
            profile(out, model, folder)
        if check:
            fingerprints = read_csv(folder / "batches.csv")
            if len(fingerprints) != batches or any(
                    int(r["batch"]) != i + 1 or int(r["images"]) != min(args.batch, count - i * args.batch)
                    for i, r in enumerate(fingerprints)):
                raise RuntimeError(f"Incomplete batch fingerprints in {folder}")
            return fingerprints
        return vals

    identity = [args.gpu, args.version, model, weight.stat().st_mtime_ns, manifest, fixed, args.tile_mib]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:20]
    cache = args.out / "cache" / f"{model}-{key}.yaml"
    if args.mode == "profile" and not args.cached:
        run("profile", {}, sampling=True)
        return
    if args.mode == "compare" or args.cached:
        # JSON is also a YAML mapping accepted by yolo cfg=...
        selected = json.loads(cache.read_text(encoding="utf-8"))
        choices = {k for _, group in candidates(model, args.batch, args.tile_mib) for opt in group for k in opt}
        if (not isinstance(selected, dict) or selected.pop("nano_defaults", False) is not False
                or not set(selected) <= choices):
            raise ValueError(f"Invalid cache {cache}")
        if args.mode == "profile":
            run("profile", selected, sampling=True)
            return
    else:
        selected = {}
        # The first pass also loads the image files into the OS cache. A cold
        # baseline would give the first candidate an artificial advantage.
        run("warmup", {})
        ref = run("initial", {})
        best = ref["ips"]
        for group, options in candidates(model, args.batch, args.tile_mib):
            previous = selected
            for j, extra in enumerate(options):
                variant = {**previous, **extra}
                try:
                    result = run(f"{group}-{j}", variant)
                except (RuntimeError, ValueError) as error:
                    print(error, flush=True)
                    continue
                if compatible(ref, result) and result["ips"] > best * 1.01:
                    selected, best = variant, result["ips"]

    # Keep validation and instrumented runs out of timed comparisons.
    if selected:
        if run("check-base", {}, check=True) != run("check-selected", selected, check=True):
            raise RuntimeError(f"Input fingerprint mismatch for {model}")
    elif args.mode == "compare":
        run("warmup", {})
    base, trial, ratios = [], [], []
    for i in range(args.repeat):
        pair = [("base", {})]
        if selected:
            pair.append(("selected", selected))
        results = {k: run(f"{k}-{i}", v) for k, v in (pair[::-1] if i % 2 else pair)}
        base.append(results["base"]["ips"])
        if not selected:
            continue
        if not compatible(results["base"], results["selected"]):
            raise RuntimeError(f"Training statistics diverged for {model}")
        trial.append(results["selected"]["ips"])
        ratios.append(trial[-1] / base[-1])
    gain = 100 * (statistics.median(ratios) - 1) if ratios else None
    accepted = gain is not None and gain >= 2 and min(ratios) > 1
    if args.mode == "tune":
        cache.parent.mkdir(parents=True, exist_ok=True)
        temp = out / cache.name
        # cfg= must reproduce the measured combination without extra defaults.
        config = {"nano_defaults": False, **selected} if accepted else {}
        temp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        temp.replace(cache)
    status = "accepted" if accepted else "rejected" if selected else "baseline_only"
    summarize(out, model, status, base=base, trial=trial, gain=gain, candidate=selected,
              cfg=cache.as_posix() if accepted else "")
    delta = f"paired {gain:+.2f}%" if ratios else "no candidate"
    print(f"{model} base {statistics.median(base):.2f} img/s, {delta}, {status}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("profile", "tune", "compare"))
    p.add_argument("--build", type=Path, default=ROOT / "build-windows-rocm-10.2.0")
    p.add_argument("--out", type=Path, default=ROOT / "runs/nano-speed")
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--images", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--side", type=int, default=640)
    p.add_argument("--tile-mib", type=int, default=1024)
    p.add_argument("--cached", action="store_true", help="Profile the cached training options")
    p.add_argument("--interval", type=int, default=16)
    p.add_argument("--repeat", type=int, default=2)
    args = p.parse_args()
    if args.cached and args.mode != "profile":
        p.error("--cached is only for profile")
    if (min(args.interval, args.batch, args.images, args.side) < 1 or args.tile_mib < 0
            or args.side % 32 or args.repeat < 2 or len(set(args.models)) != len(args.models)):
        p.error("Invalid sizes, duplicate models or fewer than two comparison rounds")
    exe = args.build.resolve() / ("yolo.exe" if (args.build / "yolo.exe").exists() else "yolo")
    args.version = hashlib.sha256(exe.read_bytes()).hexdigest()
    args.gpu = subprocess.check_output([str(exe), "checks", f"device={args.device}"], cwd=ROOT,
                                       stderr=subprocess.STDOUT).decode(errors="replace").strip()
    args.out = args.out.resolve()
    out = args.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(args.gpu, out, sep="\n", flush=True)
    (out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    failed = []
    sets = {}
    for model in args.models:
        task = MODELS[model]
        try:
            if task not in sets:
                sets[task] = dataset(task, args.images, out)
            benchmark(args, exe, out, model, sets[task])
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            print(model, error, flush=True)
            if args.mode != "profile":
                summarize(out, model, "failed", reason=str(error))
            failed.append(model)
    if failed:
        raise SystemExit("Incomplete models: " + ", ".join(failed))


if __name__ == "__main__":
    main()
