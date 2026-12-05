"""Single-GPU DiT-B/2 training and ADM gFID for the two Table 1 VAEs."""
import argparse
from collections import deque
from copy import deepcopy
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from table1 import ROOT, load_vae, preprocess, to_pixels
from models.diffusion import create_diffusion
from models.dit_models import DiT_models

REPRO = ROOT / "reproduction"
ASSETS = REPRO / "assets"
IMAGE_NET = Path("/mnt/diskb6/imagenet/imagenet_train")
DEVICE = torch.device("cuda:0")
SEED = 42
SCALE = 0.18215
BATCH = 256
MICROBATCH = 64
ENCODE_BATCH = 16
SAMPLE_BATCH = 96
SAMPLING_STEPS = 250
TRAIN_STEPS = 400_000
SAMPLES = 50_000
IMAGE_NET_SIZE = 1_281_167
SHANGHAI = ZoneInfo("Asia/Shanghai")
PHASE_ESTIMATES = {
    "encode": (IMAGE_NET_SIZE, 152.0),
    "train": (TRAIN_STEPS, 1.328),
    "sample": (SAMPLES, 5.651),
    "adm": (SAMPLES, 80.0),
}
VAES = {
    "sd": ASSETS / "kl-f8/model.ckpt",
    "eq": ASSETS / "eq-vae",
}


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def save_state(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def progress(output, tag, phase, done, total, rate, unit, detail=""):
    remaining = (total - done) / rate
    now = datetime.now(SHANGHAI)
    finish = now + timedelta(seconds=remaining)
    print(f"{tag} {phase} {done:,}/{total:,}  {rate:.3f} {unit}/s  "
          f"本阶段剩余 {remaining / 3600:.2f} 小时  预计 {finish:%m-%d %H:%M} 完成{detail}")
    if output.parent.name != "table1-gfid":
        return
    path = output.parent / "progress.json"
    stages = json.loads(path.read_text()) if path.is_file() else {}
    stages[f"{tag}/{phase}"] = {"done": done, "rate": rate}
    left = 0.0
    for variant in VAES:
        for stage, (target, initial_rate) in PHASE_ESTIMATES.items():
            prior = stages.get(f"{variant}/{stage}", {})
            left += (target - prior.get("done", 0)) / prior.get("rate", initial_rate)
    finish = now + timedelta(seconds=left)
    save_json(path, stages)
    print(f"两组预计剩余 {left / 3600:.1f} 小时，预计 {finish:%m-%d %H:%M} 完成（北京时间）")


def new_model():
    return DiT_models["DiT-B/2"](input_size=32, num_classes=1000).to(DEVICE)


def vae_for(tag):
    return load_vae(VAES[tag], VAES["eq"], DEVICE)


def open_array(path, shape, dtype, resume):
    if resume:
        array = np.load(path, mmap_mode="r+")
        if array.shape != shape or array.dtype != np.dtype(dtype):
            raise RuntimeError(f"Unexpected saved array format: {path}")
        return array
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


@torch.inference_mode()
def encode(tag, output, limit=None):
    state_path = output / "encode.json"
    done = json.loads(state_path.read_text())["done"] if state_path.is_file() else 0
    dataset = ImageFolder(IMAGE_NET, transform=preprocess)
    if len(dataset.classes) != 1000 or len(dataset) != IMAGE_NET_SIZE:
        raise RuntimeError(f"Unexpected ImageNet size: {len(dataset)} images")
    total = len(dataset) if limit is None else limit
    latent_path = output / "latents.npy"
    labels_path = output / "labels.npy"
    if done == total and latent_path.is_file() and labels_path.is_file():
        return
    loader = DataLoader(Subset(dataset, range(done, total)), batch_size=ENCODE_BATCH,
                        num_workers=8, pin_memory=True)
    vae = vae_for(tag)
    latents = open_array(latent_path, (total, 4, 32, 32), np.float16, done > 0)
    labels = open_array(labels_path, (total,), np.int64, done > 0)
    start, initial = perf_counter(), done
    print(f"{tag} encode start {done:,}/{total:,}")
    for pixels, classes in loader:
        torch.cuda.manual_seed(SEED + done)
        pixels = pixels.to(DEVICE, non_blocking=True)
        flip = torch.rand(len(pixels), 1, 1, 1, device=DEVICE) < 0.5
        pixels = torch.where(flip, pixels.flip(-1), pixels)
        encoded = vae.encode(pixels.float().div_(127.5).sub_(1)).latent_dist.sample().mul_(SCALE)
        if not torch.isfinite(encoded).all():
            raise RuntimeError("VAE encoder produced non-finite latents")
        end = done + len(classes)
        latents[done:end] = encoded.half().cpu().numpy()
        labels[done:end] = classes.numpy()
        done = end
        if done % 4096 == 0 or done == total:
            latents.flush()
            labels.flush()
            save_json(state_path, {"done": done})
            progress(output, tag, "encode", done, len(dataset),
                     (done - initial) / (perf_counter() - start), "images")


def train(tag, output, steps):
    checkpoint = output / "train.pt"
    saved = torch.load(checkpoint, map_location="cpu") if checkpoint.is_file() else None
    completed = saved["step"] if saved is not None else 0
    if completed >= steps:
        return
    torch.manual_seed(SEED)
    model = new_model().train()
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0, fused=True)
    if saved is not None:
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
        del saved

    data = torch.from_numpy(np.load(output / "latents.npy")).to(DEVICE)
    labels = torch.from_numpy(np.load(output / "labels.npy")).to(DEVICE)
    steps_per_epoch = len(labels) // BATCH
    diffusion = create_diffusion(timestep_respacing="")
    parameters = [p for p in model.parameters() if p.requires_grad]
    averages = [p for p, source in zip(ema.parameters(), model.parameters()) if source.requires_grad]
    epoch = -1
    loss_log = torch.zeros((), device=DEVICE)
    recent = deque(maxlen=10)
    start, logged = perf_counter(), completed
    print(f"{tag} train start {completed:,}/{steps:,}")
    for step in range(completed + 1, steps + 1):
        next_epoch, offset = divmod(step - 1, steps_per_epoch)
        if next_epoch != epoch:
            epoch = next_epoch
            generator = torch.Generator(device=DEVICE).manual_seed(SEED + epoch)
            order = torch.randperm(len(labels), generator=generator, device=DEVICE)
        indices = order[offset * BATCH:(offset + 1) * BATCH]
        optimizer.zero_grad(set_to_none=True)
        for part in indices.split(MICROBATCH):
            x, y = data[part].float(), labels[part]
            t = torch.randint(0, diffusion.num_timesteps, (len(part),), device=DEVICE)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = diffusion.training_losses(model, x, t, {"y": y})["loss"].sum() / BATCH
            loss.backward()
            loss_log.add_(loss.detach())
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(averages, parameters, 0.0001)

        if step % 50 == 0 or step == steps:
            mean_loss = loss_log.item() / (step - logged)
            if not np.isfinite(mean_loss):
                raise RuntimeError("DiT training produced a non-finite loss")
            recent.append((step - logged, perf_counter() - start))
            rate = sum(n for n, _ in recent) / sum(seconds for _, seconds in recent)
            progress(output, tag, "train", step, TRAIN_STEPS, rate, "steps",
                     detail=f"  loss={mean_loss:.4f}")
            logged, start = step, perf_counter()
            loss_log.zero_()
        if step % 1000 == 0 or step == steps:
            save_state(checkpoint, {"step": step, "model": model.state_dict(),
                                    "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                                    "rng": torch.cuda.get_rng_state()})


@torch.inference_mode()
def sample(tag, output, count):
    state_path = output / "sample.pt"
    state = torch.load(state_path, map_location="cpu") if state_path.is_file() else None
    done = state["done"] if state is not None else 0
    if done == count:
        return
    images = open_array(output / "samples.npy", (count, 256, 256, 3), np.uint8, done > 0)
    model = new_model().eval()
    state_dict = torch.load(output / "train.pt", map_location="cpu", mmap=True)
    model.load_state_dict(state_dict["ema"])
    del state_dict
    model.requires_grad_(False)
    vae = vae_for(tag)
    diffusion = create_diffusion(str(SAMPLING_STEPS))
    torch.manual_seed(SEED)
    if state is not None:
        torch.cuda.set_rng_state(state["rng"])
    recent = deque(maxlen=8)
    print(f"{tag} sample start {done:,}/{count:,}")
    while done < count:
        start = perf_counter()
        size = min(SAMPLE_BATCH, count - done)
        noise = torch.randn(size, 4, 32, 32, device=DEVICE)
        labels = torch.randint(1000, (size,), device=DEVICE)

        def forward(x, t, y):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(x, t, y).float()

        latents = diffusion.p_sample_loop(forward, noise.shape, noise, clip_denoised=False,
                                          model_kwargs={"y": labels}, device=DEVICE)
        for offset, chunk in enumerate(latents.split(8)):
            decoded = vae.decode(chunk / SCALE).sample
            if not torch.isfinite(decoded).all():
                raise RuntimeError("VAE decoder produced non-finite images")
            begin = done + offset * 8
            images[begin:begin + len(chunk)] = to_pixels(decoded).permute(0, 2, 3, 1).cpu().numpy()
        images.flush()
        done += size
        save_state(state_path, {"done": done, "rng": torch.cuda.get_rng_state()})
        recent.append((size, perf_counter() - start))
        rate = sum(n for n, _ in recent) / sum(seconds for _, seconds in recent)
        progress(output, tag, "sample", done, SAMPLES, rate, "images")


def evaluate(tag, output, steps):
    metrics = output / "gfid.json"
    if metrics.is_file():
        return
    import sys

    import tensorflow.compat.v1 as tf

    sys.path.insert(0, str(REPRO / "sources/guided-diffusion/evaluations"))
    from evaluator import Evaluator, FIDStatistics

    images = np.load(output / "samples.npy", mmap_mode="r")
    os.chdir(ASSETS / "adm")
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    start = perf_counter()
    with np.load("reference.parallel.npz") as reference, tf.Session(config=config) as session:
        evaluator = Evaluator(session)
        evaluator.warmup()
        batches = (images[i:i + evaluator.batch_size] for i in range(0, len(images), evaluator.batch_size))
        print(f"{tag} ADM Inception start {len(images):,} images")
        activations, _ = evaluator.compute_activations(batches)
        generated = evaluator.compute_statistics(activations)
        gfid = float(generated.frechet_distance(FIDStatistics(reference["mu"], reference["sigma"])))
    if not np.isfinite(gfid):
        raise RuntimeError("ADM produced a non-finite gFID")
    save_json(metrics, {"gfid": gfid, "n": len(images), "steps": steps,
                        "sampling_steps": SAMPLING_STEPS, "cfg_scale": 1.0})
    progress(output, tag, "adm", len(images), SAMPLES,
             len(images) / (perf_counter() - start), "images")
    print(f"{tag} gFID {gfid:.8f}  n={len(images):,}")


def write_tables(output):
    lines = [
        "# EQ-VAE 本次实验实测数据", "",
        "## 表 1 · 自编码器", "",
        "| 类型 | 自编码器 | rFID ↓ | gFID ↓ | 旋转误差 R(θ) ↓ | 缩放误差 S(s) ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, name in (("sd", "SD-VAE"), ("eq", "SD-VAE + EQ-VAE")):
        rec = json.loads((REPRO / f"results/table1-{tag}/metrics.json").read_text())
        gen = json.loads((output / tag / "gfid.json").read_text())
        if rec["n"] != SAMPLES or gen["n"] != SAMPLES or gen["steps"] != TRAIN_STEPS:
            raise RuntimeError("Unexpected sample or training count in Table 1")
        values = (rec["rfid"], gen["gfid"], rec["rotation"], rec["scale"],
                  rec["psnr"], rec["ssim"], rec["lpips"])
        lines.append("| 连续 | " + name + " | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    lines.extend([
        "", "重建和等变误差使用 50,000 张验证图。gFID 的两组 DiT-B/2 分别在各自 VAE 的潜空间训练 400K 步，"
        "每组生成 50,000 张 ImageNet 256×256 图像，CFG 1.0，使用 ADM 评测。", "",
        "## 表 2 · 生成模型", "",
        "| 模型 | 参数量 | 训练步数 | gFID ↓ |",
        "|---|---:|---:|---:|",
    ])
    for tag, name, steps in (("repa", "SiT-XL/2 + REPA", "4M"),
                             ("repa-eq", "SiT-XL/2 + REPA + EQ-VAE", "1M")):
        log = (REPRO / f"logs/{tag}-10000-adm.log").read_text()
        gfid = next(float(line.split()[1]) for line in log.splitlines() if line.startswith("FID: "))
        lines.append(f"| {name} | 675M | {steps} | {gfid:.4f} |")
    lines.extend(["", "表 2 两组各生成 10,000 张 ImageNet 256×256 图像，CFG 1.0，使用 ADM 评测。", ""])
    destination = REPRO / "ppt_assets/table1_table2_experiment_data.md"
    temporary = destination.with_suffix(".tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(destination)
    print(f"表 1 和表 2 已写入 {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "train", "sample", "adm", "tables"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--vae", choices=VAES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage == "tables":
        write_tables(output)
        return
    if args.vae is None:
        parser.error("--vae is required for this stage")
    if torch.cuda.device_count() != 1:
        parser.error("exactly one physical GPU must be exposed")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.stage == "encode":
        encode(args.vae, output, limit=1024 if args.smoke else None)
    elif args.stage == "train":
        train(args.vae, output, 12 if args.smoke else TRAIN_STEPS)
    elif args.stage == "sample":
        sample(args.vae, output, SAMPLE_BATCH if args.smoke else SAMPLES)
    else:
        evaluate(args.vae, output, 12 if args.smoke else TRAIN_STEPS)


if __name__ == "__main__":
    main()
