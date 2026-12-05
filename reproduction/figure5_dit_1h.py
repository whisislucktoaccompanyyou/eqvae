"""Continue the six Figure 5 DiT-B/2 runs on their cached ImageNet latents."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch

from figure5_dit_quick import (
    ASSETS, BATCH, DEVICE, MICROBATCH, OUTPUT as SOURCE, ROWS, SAMPLING_STEPS,
    SAMPLES, SEED, SHAPE, VAES, sample,
)
from table1_gfid import save_json
from table1_rows3_10 import train_generator

OUTPUT = SOURCE.with_name("figure5-dit-1h")
START_STEP = 100
PILOT_STEPS = 20
TRAIN_IMAGES = 4000
BUDGET_SECONDS = 3600
# Previous run: 16 minutes of sampling, 2.5 minutes of ADM and rendering.
# Leave the rest for checkpoint and model I/O.
RESERVE_SECONDS = 23 * 60
SETTINGS = {
    "train_images": TRAIN_IMAGES,
    "sample_images": SAMPLES,
    "sampler": "DDPM",
    "sampling_steps": SAMPLING_STEPS,
    "cfg_scale": 1.0,
    "batch": BATCH,
    "microbatch": MICROBATCH,
    "seed": SEED,
}


def check_inputs():
    config = json.loads((SOURCE / "config.json").read_text())
    if config["steps"] != START_STEP or any(config.get(key) != value for key, value in SETTINGS.items()):
        raise ValueError(f"Unexpected run configuration: {SOURCE / 'config.json'}")
    manifest = json.loads((SOURCE / "train_manifest.json").read_text())
    expected_labels = np.asarray([label for _, label in manifest])
    if not np.array_equal(np.sort(expected_labels), np.repeat(np.arange(1000), 4)):
        raise ValueError("Expected four ImageNet training images per class")
    for path in (ASSETS / "adm/reference.parallel.npz", ASSETS / "adm/classify_image_graph_def.pb"):
        if not path.is_file():
            raise FileNotFoundError(path)
    for row in ROWS:
        previous = SOURCE / row
        if json.loads((previous / "encode.json").read_text())["done"] != TRAIN_IMAGES:
            raise ValueError(f"{row}: incomplete latent encoding")
        latents = np.load(previous / "latents.npy", mmap_mode="r")
        labels = np.load(previous / "labels.npy", mmap_mode="r")
        if (latents.shape != (TRAIN_IMAGES, *SHAPE) or latents.dtype != np.float16
                or not np.isfinite(latents).all()):
            raise ValueError(f"{row}: invalid cached latents")
        if labels.dtype != np.int64 or not np.array_equal(labels, expected_labels):
            raise ValueError(f"{row}: cached labels do not match the source manifest")
        checkpoint = torch.load(previous / "train.pt", map_location="cpu", mmap=True, weights_only=True)
        if checkpoint["step"] != START_STEP or not all(
            key in checkpoint and checkpoint[key] is not None for key in ("model", "ema", "optimizer", "rng")
        ):
            raise ValueError(f"{row}: expected a resumable step-{START_STEP} DiT checkpoint")
        for name in ("config.json", "diffusion_pytorch_model.safetensors"):
            if not (VAES / row / name).is_file():
                raise FileNotFoundError(VAES / row / name)
    print("图 5 输入检查通过。已找到六组 DiT 检查点、潜变量和 VAE 权重。")


def stage_inputs():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for row in ROWS:
        destination = OUTPUT / row
        destination.mkdir(exist_ok=True)
        for name in ("latents.npy", "labels.npy", "train.pt"):
            path = destination / name
            if not path.exists():
                # Training replaces train.pt atomically, leaving the source checkpoint intact.
                path.hardlink_to(SOURCE / row / name)


def training_target(rate, elapsed):
    seconds_left = max(0, BUDGET_SECONDS - RESERVE_SECONDS - elapsed)
    possible_steps = (seconds_left * rate / 1.05 + PILOT_STEPS) / len(ROWS)
    extra_steps = max(PILOT_STEPS, int(possible_steps // 25) * 25)
    return min(300, START_STEP + extra_steps)


def generate():
    started = perf_counter()
    check_inputs()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The Figure 5 runner must expose only physical GPU 1")
    torch.set_num_threads(2)
    torch.cuda.set_device(DEVICE)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    stage_inputs()

    config_path = OUTPUT / "config.json"
    if config_path.is_file():
        steps = json.loads(config_path.read_text())["steps"]
        print(f"按已保存的配置继续，每组 DiT-B/2 训练到 {steps} 步。")
    else:
        row = ROWS[0]
        print(f"Figure 5 {row} phase pilot，续训 {PILOT_STEPS} 步测速")
        rate = train_generator(row, OUTPUT / row, "DiT-B/2", SHAPE, START_STEP + PILOT_STEPS, BATCH, MICROBATCH)
        if rate is None:
            # The pilot checkpoint can exist if a previous run exited before writing config.json.
            print("已找到测速检查点，按历史保守吞吐 0.40 steps/s 估算。")
            rate = 0.40
        elapsed = perf_counter() - started
        steps = training_target(rate, elapsed)
        save_json(config_path, {
            **SETTINGS, "steps": steps, "resume_from_step": START_STEP, "source": str(SOURCE),
            "sample_weights": "online", "pilot_steps_per_second": rate,
        })
        remaining_updates = len(ROWS) * (steps - START_STEP) - PILOT_STEPS
        estimated_minutes = (elapsed + 1.05 * remaining_updates / rate + RESERVE_SECONDS) / 60
        print(f"测速 {rate:.3f} steps/s。六组统一训练到 {steps} 步，"
              f"预计从启动到出图约 {estimated_minutes:.0f} 分钟。")

    for index, row in enumerate(ROWS, start=1):
        destination = OUTPUT / row
        print(f"Figure 5 {row} phase train ({index}/{len(ROWS)})")
        train_generator(row, destination, "DiT-B/2", SHAPE, steps, BATCH, MICROBATCH)
        print(f"Figure 5 {row} phase sample，使用训练结束时的模型权重")
        sample(row, destination, weight_key="model")
        print(f"图 5 已完成 {index}/{len(ROWS)} 组采样，已用 {(perf_counter() - started) / 60:.1f} 分钟。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "generate"))
    args = parser.parse_args()
    if args.phase == "preflight":
        check_inputs()
    else:
        generate()


if __name__ == "__main__":
    main()
