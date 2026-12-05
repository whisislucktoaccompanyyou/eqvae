"""Run the six-point, 30-minute Figure 5 experiment with the verified VAEs."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import torch
from torchvision.datasets.folder import IMG_EXTENSIONS

from table1 import ROOT, load_vae, to_pixels
from table1_rows3_10 import ImageList, encode, train_generator
from table1_gfid import new_model, open_array, progress, save_json, save_state
from models.diffusion import create_diffusion

REPRO = ROOT / "reproduction"
VAES = REPRO / "results/figure5-imagenet-6000"
OUTPUT = REPRO / "results/figure5-dit-30min"
ASSETS = REPRO / "assets"
TRAIN = Path("/mnt/diskb6/imagenet/imagenet_train")
DEVICE = torch.device("cuda:0")
SEED = 42
BATCH = 256
MICROBATCH = 32
SHAPE = (4, 32, 32)
ROWS = [f"epoch-{epoch:02d}" for epoch in range(6)]
SAMPLES = 1000
SAMPLING_STEPS = 50


def prepare(output):
    validation = json.loads((VAES / "validation.json").read_text())
    if [entry["epoch"] for entry in validation] != list(range(6)) or any(
        entry["images"] != 2000 or any(not math.isfinite(value) for value in entry.values())
        for entry in validation
    ):
        raise ValueError("Expected finite 2,000-image validation results for all six checkpoints")
    for row in ROWS:
        for filename in ("config.json", "diffusion_pytorch_model.safetensors"):
            if not (VAES / row / filename).is_file():
                raise FileNotFoundError(VAES / row / filename)
    for path in (ASSETS / "adm/reference.parallel.npz", ASSETS / "adm/classify_image_graph_def.pb"):
        if not path.is_file():
            raise FileNotFoundError(path)
    excluded = set(json.loads((VAES / "train_manifest.json").read_text())["images"])
    manifest = output / "train_manifest.json"
    classes = sorted(folder for folder in TRAIN.iterdir() if folder.is_dir())
    if len(classes) != 1000:
        raise ValueError("Expected 1,000 ImageNet classes")
    if manifest.is_file():
        images = json.loads(manifest.read_text())
    else:
        rng = random.Random(SEED + 10)
        images = []
        for label, folder in enumerate(classes):
            pool = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS
                          and f"{folder.name}/{p.name}" not in excluded)
            images.extend((f"{folder.name}/{name}", label) for name in rng.sample(pool, 4))
        save_json(manifest, images)
    counts = Counter(label for _, label in images)
    if counts != {label: 4 for label in range(1000)} or len({p for p, _ in images}) != 4000:
        raise ValueError("Expected exactly four distinct training images per class")
    if any(path in excluded or Path(path).parent.name != classes[label].name for path, label in images):
        raise ValueError("Training list overlaps the VAE fine-tuning set or has incorrect labels")
    return ImageList(TRAIN, images)


def load_checkpoint(row):
    return load_vae(VAES / row, ASSETS / "eq-vae", DEVICE)


@torch.inference_mode()
def sample(row, output, *, weight_key="ema"):
    marker = output / "sample.pt"
    state = torch.load(marker, map_location="cpu", weights_only=True) if marker.is_file() else None
    done = state["done"] if state is not None else 0
    images = open_array(output / "samples.npy", (SAMPLES, 256, 256, 3), np.uint8, done > 0)
    if done == SAMPLES:
        return
    model = new_model().eval().requires_grad_(False)
    payload = torch.load(output / "train.pt", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(payload[weight_key])
    del payload
    vae = load_checkpoint(row)
    scale = vae.config.scaling_factor
    shift = vae.config.shift_factor or 0.0
    diffusion = create_diffusion(str(SAMPLING_STEPS))
    torch.manual_seed(SEED + 1)
    if state is not None:
        torch.cuda.set_rng_state(state["rng"])

    def denoise(x, timestep, y):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x, timestep, y).float()

    first, start = done, perf_counter()
    while done < SAMPLES:
        count = min(48, SAMPLES - done)
        labels = torch.arange(done, done + count, device=DEVICE)
        noise = torch.randn(count, *SHAPE, device=DEVICE)
        latents = diffusion.p_sample_loop(denoise, noise.shape, noise, clip_denoised=False,
                                         model_kwargs={"y": labels}, device=DEVICE)
        for index, chunk in enumerate(latents.split(4)):
            decoded = vae.decode(chunk / scale + shift).sample
            if decoded.shape[1:] != (3, 256, 256) or not torch.isfinite(decoded).all():
                raise RuntimeError(f"{row}: invalid decoded images")
            offset = done + index * 4
            images[offset:offset + len(chunk)] = to_pixels(decoded).permute(0, 2, 3, 1).cpu().numpy()
        images.flush()
        done += count
        save_state(marker, {"done": done, "rng": torch.cuda.get_rng_state()})
        if done % 240 == 0 or done == SAMPLES:
            progress(output, row, "sample", done, SAMPLES, (done - first) / (perf_counter() - start), "images")


def generate(output):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only physical GPU 1")
    torch.set_num_threads(2)
    torch.cuda.set_device(DEVICE)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dataset = prepare(output)
    run_started = perf_counter()
    row = ROWS[0]
    destination = output / row
    destination.mkdir(exist_ok=True)
    config_path = output / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text())
    else:
        print("Pilot: encode epoch 0 and time 8 DiT-B/2 optimizer updates")
        vae = load_checkpoint(row)
        encode(row, vae, destination, dataset, SHAPE, False)
        del vae
        pilot_started = perf_counter()
        train_generator(row, destination, "DiT-B/2", SHAPE, 8, BATCH, MICROBATCH)
        pilot_seconds = perf_counter() - pilot_started
        # Include model loading and checkpoint cost to keep the estimate conservative.
        # Reserve roughly half of the budget for encoding, sampling and ADM.
        projected = (perf_counter() - run_started) + (150 * 6 - 8) * pilot_seconds / 8 + 780
        steps = 150 if projected <= 1800 else 100
        config = {"steps": steps, "train_images": len(dataset), "sample_images": SAMPLES,
                  "sampler": "DDPM", "sampling_steps": SAMPLING_STEPS, "cfg_scale": 1.0,
                  "batch": BATCH, "microbatch": MICROBATCH, "seed": SEED,
                  "pilot_seconds_including_io": pilot_seconds}
        save_json(config_path, config)
        print(f"Pilot took {pilot_seconds:.1f} s including I/O. All six models will train for {steps} steps.")
    steps = config["steps"]

    for row in ROWS:
        destination = output / row
        destination.mkdir(exist_ok=True)
        if not (destination / "sample.pt").is_file() or torch.load(
            destination / "sample.pt", map_location="cpu", weights_only=True
        )["done"] != SAMPLES:
            if not (destination / "encode.json").is_file() or json.loads(
                (destination / "encode.json").read_text()
            )["done"] != len(dataset):
                print(f"Figure 5 {row} phase encode")
                vae = load_checkpoint(row)
                encode(row, vae, destination, dataset, SHAPE, False)
                del vae
            print(f"Figure 5 {row} phase train")
            train_generator(row, destination, "DiT-B/2", SHAPE, steps, BATCH, MICROBATCH)
            print(f"Figure 5 {row} phase sample")
            sample(row, destination)
        print(f"Figure 5 {row} samples ready; elapsed {(perf_counter() - run_started) / 60:.1f} min")


def measure(output):
    import tensorflow.compat.v1 as tf

    sys.path.insert(0, str(REPRO / "sources/guided-diffusion/evaluations"))
    from evaluator import Evaluator, FIDStatistics

    os.chdir(ASSETS / "adm")
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    with np.load("reference.parallel.npz") as reference, tf.Session(config=config) as session:
        target = FIDStatistics(reference["mu"], reference["sigma"])
        evaluator = Evaluator(session, batch_size=32)
        evaluator.warmup()
        for row in ROWS:
            result = output / row / "gfid.json"
            if result.is_file():
                continue
            samples = output / row / "samples.npy"
            images = np.load(samples, mmap_mode="r")
            marker = torch.load(samples.with_name("sample.pt"), map_location="cpu", weights_only=True)
            if marker["done"] != SAMPLES or images.shape != (SAMPLES, 256, 256, 3) or images.dtype != np.uint8:
                raise ValueError(f"{row}: incomplete ADM inputs")
            print(f"Figure 5 {row} phase ADM")
            batches = (images[i:i + evaluator.batch_size] for i in range(0, SAMPLES, evaluator.batch_size))
            activations, _ = evaluator.compute_activations(batches)
            actual = evaluator.compute_statistics(activations)
            gfid = float(actual.frechet_distance(target))
            if not math.isfinite(gfid) or gfid < 0:
                raise ValueError(f"{row}: invalid gFID {gfid}")
            save_json(result, {"epoch": int(row[-2:]), "images": SAMPLES, "gfid": gfid})
            print(f"Figure 5 {row} gFID-1K {gfid:.4f}")


def render(output):
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = json.loads((output / "config.json").read_text())
    metrics = [json.loads((output / row / "gfid.json").read_text()) for row in ROWS]
    if [row["epoch"] for row in metrics] != list(range(6)) or any(
        row["images"] != SAMPLES or not math.isfinite(row["gfid"]) for row in metrics
    ):
        raise ValueError("Expected all six comparable gFID results")
    save_json(output / "figure5_results.json", {"config": config, "points": metrics})
    with (output / "figure5_results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("vae_epoch", "gfid_1k", "dit_training_steps", "generated_images"))
        for row in metrics:
            writer.writerow((row["epoch"], row["gfid"], config["steps"], row["images"]))

    epochs = [row["epoch"] for row in metrics]
    scores = [row["gfid"] for row in metrics]
    fig, ax = plt.subplots(figsize=(7.0, 4.4), layout="constrained")
    ax.plot(epochs, scores, color="#17647a", marker="o", linewidth=2)
    for epoch, score in zip(epochs, scores, strict=True):
        ax.annotate(f"{score:.1f}", (epoch, score), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=9)
    ax.margins(y=0.16)
    ax.set(xticks=epochs, xlabel="EQ-VAE fine-tuning epochs", ylabel="gFID-1K",
           title=f"Figure 5 short run · {config['steps']} DiT-B/2 steps per point")
    ax.grid(alpha=0.25)
    fig.savefig(output / "figure5_gfid_1k.png", dpi=220)
    fig.savefig(output / "figure5_gfid_1k.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "adm", "render"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    {"generate": generate, "adm": measure, "render": render}[args.phase](output)


if __name__ == "__main__":
    main()
