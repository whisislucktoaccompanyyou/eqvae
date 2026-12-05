"""Evaluate the ten new Table 2 rows on one GPU and merge the existing REPA rows."""
import argparse
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from time import perf_counter, time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
from torchvision.datasets.folder import IMG_EXTENSIONS

from table1 import ROOT, load_vae, to_pixels
from table1_gfid import open_array, progress, save_json, save_state
from table1_rows3_10 import ImageList, encode
from models.dit_models import DiT_models
from models.diffusion import create_diffusion

REPRO = ROOT / "reproduction"
ASSETS = REPRO / "assets"
UPSTREAM = REPRO / "sources/REPA"
OUTPUT = REPRO / "results/table2-short"
TRAIN = Path("/mnt/diskb6/imagenet/imagenet_train")
VAES = {"base": ASSETS / "sd-vae-ft-ema", "eq": ASSETS / "eq-vae"}
ARCHITECTURES = ("DiT-B/2", "SiT-B/2", "DiT-XL/2", "SiT-XL/2")
DEVICE = torch.device("cuda:0")
SHAPE = (4, 32, 32)
BATCH = 128
IMAGES_PER_CLASS = 20
SAMPLES = 1000
SAMPLING_STEPS = 50
BUDGET = 6 * 3600
SEED = 42


def import_upstream(name, relative_path):
    spec = spec_from_file_location(name, UPSTREAM / relative_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assets_required():
    paths = [ASSETS / "adm" / name for name in ("reference.parallel.npz", "classify_image_graph_def.pb")]
    paths += [UPSTREAM / name for name in ("models/sit.py", "samplers.py")]
    paths += [path / name for path in VAES.values()
              for name in ("config.json", "diffusion_pytorch_model.safetensors")]
    return paths


def repa_results():
    rows = []
    for name, steps, tag in (("SiT-XL/2 + REPA", "4M", "repa"),
                             ("SiT-XL/2 + REPA + EQ-VAE", "1M", "repa-eq")):
        log = REPRO / f"logs/{tag}-10000-adm.log"
        values = re.findall(r"^FID:\s+([^\s]+)", log.read_text(), re.MULTILINE)
        if len(values) != 1 or not math.isfinite(float(values[0])):
            raise ValueError(f"Expected one finite FID in {log}")
        completed = json.loads((REPRO / f"results/{tag}-10000/sampling.json").read_text())
        if completed["samples"] != 10_000:
            raise ValueError(f"Unexpected REPA sample count for {tag}")
        rows.append({"name": name, "params": "675M", "steps": steps,
                     "images": 10_000, "gfid": float(values[0])})
    return rows


def preflight():
    for path in [TRAIN, *assets_required()]:
        if not path.exists():
            raise FileNotFoundError(path)
    for path in VAES.values():
        config = json.loads((path / "config.json").read_text())
        if config["latent_channels"] != 4 or len(config["block_out_channels"]) != 4:
            raise ValueError(f"Expected a 4-channel, 8× VAE at {path}")
    repa_results()


def inputs(output, smoke):
    classes = sorted(path for path in TRAIN.iterdir() if path.is_dir())
    if len(classes) != 1000:
        raise ValueError("Expected all 1,000 ImageNet classes")
    manifest = output / "train_manifest.json"
    if manifest.is_file():
        images = json.loads(manifest.read_text())
    else:
        rng = random.Random(SEED)
        images = []
        for label, folder in enumerate(classes):
            files = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS and p.is_file())
            images.extend((f"{folder.name}/{name}", label) for name in rng.sample(files, IMAGES_PER_CLASS))
        save_json(manifest, images)
    if Counter(label for _, label in images) != {label: IMAGES_PER_CLASS for label in range(1000)}:
        raise ValueError("Expected 20 images per ImageNet class")
    if len({name for name, _ in images}) != len(images) or any(
        Path(name).parent.name != classes[label].name for name, label in images
    ):
        raise ValueError("Invalid ImageNet manifest labels or duplicate images")
    if smoke:
        images = random.Random(SEED + 1).sample(images, BATCH)
    return ImageList(TRAIN, images)


def setup_model(architecture):
    torch.manual_seed(SEED)
    if architecture.startswith("SiT"):
        models = import_upstream("table2_sit", "models/sit.py").SiT_models
        return models[architecture](input_size=32, num_classes=1000, z_dims=[],
                                    path_type="linear", fused_attn=True, qk_norm=False).to(DEVICE)
    return DiT_models[architecture](input_size=32, num_classes=1000).to(DEVICE)


def predict(model, images, timesteps, labels):
    # DiT and SiT share the same transformer trunk. The SiT rows here have no REPA projector.
    hidden = model.x_embedder(images) + model.pos_embed
    condition = model.t_embedder(timesteps) + model.y_embedder(labels, model.training)
    for block in model.blocks:
        if model.training:
            hidden = checkpoint(block, hidden, condition, use_reentrant=False)
        else:
            hidden = block(hidden, condition)
    return model.unpatchify(model.final_layer(hidden, condition))


def train_step(model, optimizer, diffusion, data, labels, microbatch):
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=DEVICE)
    for x, y in zip(data.split(microbatch), labels.split(microbatch), strict=True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if diffusion is None:
                t = torch.rand(len(x), device=DEVICE)
                noise = torch.randn_like(x)
                weight = t.view(-1, 1, 1, 1)
                pred = predict(model, torch.lerp(x, noise, weight), t, y)
                loss = (pred.float() - (noise - x)).square().mean()
            else:
                t = torch.randint(0, diffusion.num_timesteps, (len(y),), device=DEVICE)
                loss = diffusion.training_losses(lambda z, t, y: predict(model, z, t, y),
                                                   x, t, {"y": y})["loss"].mean()
            loss = loss * (len(y) / len(labels))
        loss.backward()
        total += loss.detach()
    optimizer.step()
    return total


@torch.inference_mode()
def sample_batch(model, architecture, vae, labels):
    noise = torch.randn(len(labels), *SHAPE, device=DEVICE)

    def denoise(x, t, y):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return predict(model, x, t, y).float()

    if architecture.startswith("SiT"):
        euler = import_upstream("table2_samplers", "samplers.py").euler_sampler
        latents = euler(lambda x, t, y: (denoise(x, t, y), []), noise, labels, num_steps=SAMPLING_STEPS)
    else:
        diffusion = create_diffusion(str(SAMPLING_STEPS))
        latents = diffusion.p_sample_loop(denoise, noise.shape, noise, clip_denoised=False,
                                           model_kwargs={"y": labels}, device=DEVICE)
    scale = vae.config.scaling_factor
    shift = vae.config.get("shift_factor") or 0.0
    parts = []
    for chunk in latents.float().split(4):
        decoded = vae.decode(chunk / scale + shift).sample
        if decoded.shape[1:] != (3, 256, 256) or not torch.isfinite(decoded).all():
            raise RuntimeError(f"{architecture}: invalid decoded images")
        parts.append(to_pixels(decoded).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(parts)


def train_state(model):
    return torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, fused=True)


def benchmark_model(architecture, data, labels, microbatch, sample_size):
    model = setup_model(architecture).train()
    optimizer = train_state(model)
    diffusion = create_diffusion("") if architecture.startswith("DiT") else None
    indices = torch.randperm(len(labels), device=DEVICE)[:BATCH]
    x, y = data[indices].float(), labels[indices]
    for _ in range(2):
        loss = train_step(model, optimizer, diffusion, x, y, microbatch)
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(4):
        loss = train_step(model, optimizer, diffusion, x, y, microbatch)
    torch.cuda.synchronize()
    seconds_per_step = (perf_counter() - start) / 4
    if not torch.isfinite(loss):
        raise ValueError(f"{architecture}: non-finite benchmark loss")
    del optimizer
    torch.cuda.empty_cache()
    vae = load_vae(VAES["base"], VAES["eq"], DEVICE)
    model.eval()
    start = perf_counter()
    sample_batch(model, architecture, vae, torch.arange(sample_size, device=DEVICE))
    seconds_per_image = (perf_counter() - start) / sample_size
    return {"step_seconds": seconds_per_step, "image_seconds": seconds_per_image,
            "microbatch": microbatch, "sample_batch": sample_size}


def select_steps(timings, elapsed):
    b_step = 2 * sum(timings[key]["step_seconds"] for key in ARCHITECTURES[:2])
    xl_step = 4 * timings["DiT-XL/2"]["step_seconds"] + 2 * timings["SiT-XL/2"]["step_seconds"]
    sampling = SAMPLES * sum(
        count * timings[key]["image_seconds"]
        for key, count in zip(ARCHITECTURES, (2, 2, 4, 2), strict=True)
    )
    # Allow 10 percent for shared-load drift and 25 minutes for ADM, I/O and retries.
    available = (BUDGET - elapsed - 25 * 60) / 1.1 - sampling
    steps = min(400, math.floor(available / (b_step + xl_step) / 50) * 50)
    if steps < 50:
        raise RuntimeError("Measured GPU load leaves insufficient time for even 50 steps per model")
    return steps, elapsed + 1.1 * (sampling + steps * (b_step + xl_step)) + 25 * 60


def latents(output, variant):
    root = output / f"latents-{variant}"
    data = torch.from_numpy(np.load(root / "latents.npy")).to(DEVICE)
    labels = torch.from_numpy(np.load(root / "labels.npy")).to(DEVICE)
    return data, labels


def plan(output, started, smoke):
    if (output / "plan.json").is_file():
        return json.loads((output / "plan.json").read_text())
    timings = {}
    data, labels = latents(output, "base")
    for architecture in ARCHITECTURES:
        microbatch, sample_size = (8, 16) if "XL" in architecture else (32, 48)
        while True:
            try:
                record = benchmark_model(architecture, data, labels, microbatch, sample_size)
            except torch.OutOfMemoryError:
                if microbatch == 2 or sample_size <= 4:
                    raise
            else:
                break
            torch.cuda.empty_cache()
            microbatch //= 2
            sample_size //= 2
            print(f"{architecture} benchmark reducing microbatch to {microbatch}, sample batch to {sample_size}")
        timings[architecture] = record
        print(f"{architecture} benchmark {1 / record['step_seconds']:.3f} steps/s, "
              f"{1 / record['image_seconds']:.2f} images/s")
        torch.cuda.empty_cache()
    if smoke:
        steps, projected = 2, 0
    else:
        steps, projected = select_steps(timings, perf_counter() - started)
    config = {"short_steps": steps, "batch": BATCH, "samples": 32 if smoke else SAMPLES,
              "sampling_steps": SAMPLING_STEPS, "seed": SEED, "cfg_scale": 1.0,
              "train_images": len(labels), "sample_weights": "online", "timings": timings,
              "eta_minutes": round(projected / 60, 1), "configured_at": time()}
    save_json(output / "plan.json", config)
    print(f"Table 2 plan short={steps}, DiT-XL long={5 * steps // 2}/{3 * steps // 2}, "
          f"estimated total {config['eta_minutes']} min")
    return config


def milestones(config, architecture, variant):
    short = config["short_steps"]
    if architecture == "DiT-XL/2":
        return (("short", short), ("long", short * (5 if variant == "base" else 3) // 2))
    return (("short", short),)


def model_key(architecture, variant):
    return f"{architecture.replace('/', '-')}-{variant}"


def row_path(output, architecture, variant, stage):
    return output / model_key(architecture, variant) / stage


def train_to(model, optimizer, architecture, data, labels, target, microbatch, path, tag, current):
    if current == target:
        return
    diffusion = create_diffusion("") if architecture.startswith("DiT") else None
    batches = len(labels) // BATCH
    previous_epoch = -1
    loss_sum = torch.zeros((), device=DEVICE)
    start, last = perf_counter(), current
    model.train()
    for step in range(current + 1, target + 1):
        epoch, position = divmod(step - 1, batches)
        if epoch != previous_epoch:
            rng = torch.Generator(device=DEVICE).manual_seed(SEED + epoch)
            order = torch.randperm(len(labels), generator=rng, device=DEVICE)
            previous_epoch = epoch
        idx = order[position * BATCH:(position + 1) * BATCH]
        loss_sum += train_step(model, optimizer, diffusion, data[idx].float(), labels[idx], microbatch)
        if step % 20 == 0 or step == target:
            average = loss_sum.item() / (step - last)
            if not math.isfinite(average):
                raise RuntimeError(f"{tag}: non-finite training loss")
            now = perf_counter()
            progress(path.parent, tag, "train", step, target, (step - last) / (now - start),
                     "steps", f"  loss={average:.5f}")
            loss_sum.zero_()
            start, last = now, step
        if step % 100 == 0 or step == target:
            save_state(path, {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                              "rng": torch.cuda.get_rng_state()})


def sampled(path, count):
    marker = path / "sample.pt"
    if marker.is_file() and (path / "samples.npy").is_file():
        return torch.load(marker, map_location="cpu", weights_only=True)["done"] == count
    return False


def sample_to(model, architecture, vae, path, count, batch, tag):
    path.mkdir(parents=True, exist_ok=True)
    marker = path / "sample.pt"
    state = torch.load(marker, map_location="cpu", weights_only=True) if marker.is_file() else None
    done = state["done"] if state else 0
    images = open_array(path / "samples.npy", (count, 256, 256, 3), np.uint8, done > 0)
    model.eval()
    initial, start = done, perf_counter()
    while done < count:
        size = min(batch, count - done)
        labels = torch.arange(done, done + size, device=DEVICE) % 1000
        # Sampling is reproducible on resume and never changes the training RNG stream.
        with torch.random.fork_rng(devices=[DEVICE]):
            torch.cuda.manual_seed(SEED + 100 + done)
            images[done:done + size] = sample_batch(model, architecture, vae, labels)
        images.flush()
        done += size
        save_state(marker, {"done": done})
        if done % (batch * 4) == 0 or done == count:
            progress(path, tag, "sample", done, count, (done - initial) / (perf_counter() - start), "images")


def run_model(output, config, architecture, variant):
    targets = milestones(config, architecture, variant)
    count = config["samples"]
    if all(sampled(row_path(output, architecture, variant, stage), count) for stage, _ in targets):
        return
    root = output / model_key(architecture, variant)
    root.mkdir(exist_ok=True)
    path = root / "train.pt"
    model = setup_model(architecture)
    optimizer = train_state(model)
    current = 0
    if path.is_file():
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
        current = saved["step"]
        del saved
    data, labels = latents(output, variant)
    timing = config["timings"][architecture]
    for stage, target in targets:
        destination = row_path(output, architecture, variant, stage)
        tag = f"{root.name}-{stage}"
        if sampled(destination, count):
            continue
        if current > target:
            raise RuntimeError(f"{tag}: checkpoint advanced before samples were saved")
        print(f"Table 2 {tag} train {current}/{target}")
        train_to(model, optimizer, architecture, data, labels, target, timing["microbatch"], path, tag, current)
        current = target
        vae = load_vae(VAES[variant], VAES["eq"], DEVICE)
        print(f"Table 2 {tag} sample")
        sample_to(model, architecture, vae, destination, count, timing["sample_batch"], tag)
        del vae
        torch.cuda.empty_cache()


def generate(output, smoke):
    preflight()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only physical GPU 1")
    torch.set_num_threads(2)
    torch.cuda.set_device(DEVICE)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    started = perf_counter()
    dataset = inputs(output, smoke)
    for variant, path in VAES.items():
        destination = output / f"latents-{variant}"
        destination.mkdir(exist_ok=True)
        marker = destination / "encode.json"
        if marker.is_file() and json.loads(marker.read_text())["done"] == len(dataset):
            continue
        print(f"Table 2 encode {variant} ({len(dataset):,} images)")
        vae = load_vae(path, VAES["eq"], DEVICE)
        encode(variant, vae, destination, dataset, SHAPE, False)
        del vae
        torch.cuda.empty_cache()
    config = plan(output, started, smoke)
    for architecture in ARCHITECTURES:
        for variant in VAES:
            run_model(output, config, architecture, variant)
            torch.cuda.empty_cache()


def experiment_rows(config):
    for architecture in ARCHITECTURES:
        for variant in VAES:
            yield architecture, variant, "short", config["short_steps"]
    for variant in VAES:
        stage, steps = milestones(config, "DiT-XL/2", variant)[1]
        yield "DiT-XL/2", variant, stage, steps


def measure(output):
    import tensorflow.compat.v1 as tf

    sys.path.insert(0, str(REPRO / "sources/guided-diffusion/evaluations"))
    from evaluator import Evaluator, FIDStatistics

    settings = json.loads((output / "plan.json").read_text())
    count = settings["samples"]
    os.chdir(ASSETS / "adm")
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    with np.load("reference.parallel.npz") as reference, tf.Session(config=config) as session:
        target = FIDStatistics(reference["mu"], reference["sigma"])
        evaluator = Evaluator(session, batch_size=16)
        evaluator.warmup()
        for architecture, variant, stage, steps in experiment_rows(settings):
            path = row_path(output, architecture, variant, stage)
            if (path / "gfid.json").is_file():
                continue
            if not sampled(path, count):
                raise ValueError(f"Incomplete images in {path}")
            images = np.load(path / "samples.npy", mmap_mode="r")
            if images.shape != (count, 256, 256, 3) or images.dtype != np.uint8:
                raise ValueError(f"Invalid image array in {path}")
            print(f"Table 2 ADM {path.parent.name}/{stage}")
            batches = (images[i:i + evaluator.batch_size] for i in range(0, count, evaluator.batch_size))
            activations, _ = evaluator.compute_activations(batches)
            actual = evaluator.compute_statistics(activations)
            gfid = float(actual.frechet_distance(target))
            if not math.isfinite(gfid) or gfid < 0:
                raise ValueError(f"Invalid gFID in {path}")
            record = {"architecture": architecture, "variant": variant, "stage": stage,
                      "steps": steps, "images": count, "gfid": gfid}
            save_json(path / "gfid.json", record)
            print(f"Table 2 {path.parent.name}/{stage} gFID {gfid:.4f}")


def render(output):
    config = json.loads((output / "plan.json").read_text())
    rows = []
    for architecture, variant, stage, steps in experiment_rows(config):
        path = row_path(output, architecture, variant, stage)
        record = json.loads((path / "gfid.json").read_text())
        expected = (architecture, variant, stage, steps, config["samples"])
        if tuple(record[key] for key in ("architecture", "variant", "stage", "steps", "images")) != expected:
            raise ValueError(f"Mismatched gFID result in {path}")
        record["name"] = architecture + (" + EQ-VAE" if variant == "eq" else "")
        record["params"] = "675M" if "XL" in architecture else "130M"
        rows.append(record)
    rows.extend(repa_results())
    save_json(output / "table2_results.json", {"config": config, "rows": rows})
    lines = ["# 表 2 · 本地实测结果", "",
             "| 模型 | 参数量 | 训练步数 | gFID ↓ |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['params']} | {row['steps']} | {row['gfid']:.4f} |")
    lines += ["", f"前十行使用 {config['train_images']:,} 张 ImageNet 训练图，"
              f"每行生成 {config['samples']:,} 张图，采样 50 步，CFG 1.0。"
              "DiT 使用 DDPM，SiT 使用线性路径的 Euler 采样。"
              "第 9–10 行分别从第 5–6 行继续训练。末两行沿用 10,000 张图的 REPA 实测。", ""]
    destination = output / "table2_results.md"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(destination)
    print(f"Table 2 saved {len(rows)} rows to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "generate", "adm", "render"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.phase == "preflight":
        preflight()
        print("Table 2 VAE, ADM and REPA inputs are ready")
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.phase == "generate":
        generate(output, args.smoke)
    elif args.phase == "adm":
        measure(output)
    else:
        render(output)


if __name__ == "__main__":
    main()
