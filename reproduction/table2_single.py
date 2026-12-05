"""Sample on one GPU while retaining the baseline's original index and RNG streams."""
import argparse
from collections import deque
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
from table2 import AutoencoderKL, euler_maruyama_sampler, load_model, save_grid

REPRODUCTION = Path(__file__).resolve().parent
RESULTS = REPRODUCTION / "results"
ASSETS = REPRODUCTION / "assets"
MODELS = {
    "repa": ("repa/sit_xl_2_repa_256.pt", "sd-vae-ft-ema"),
    "repa-eq": ("repa-eq/1000000.pt", "eq-vae"),
}


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def baseline_indices(count, split):
    evens = np.arange(0, count, 2)
    odds = np.arange(1, count, 2)
    return (evens[:split], np.concatenate((odds, evens[split:])))


def prepare(tag, target):
    output = RESULTS / f"{tag}-{target}"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint, decoder = (ASSETS / file for file in MODELS[tag])
    if tag == "repa":
        backing = RESULTS / "repa-50000"
        config = json.loads((backing / "sampling_config.json").read_text())
        for key, expected in dict(world_size=2, num_steps=250, seed=0, cfg_scale=1.0, precision="bf16").items():
            if config[key] != expected:
                raise ValueError(f"Unexpected baseline resume setting: {key}={config[key]}")
        if Path(config["ckpt"]).resolve() != checkpoint or Path(config["vae"]).resolve() != decoder:
            raise ValueError("Existing baseline checkpoint or decoder differs")
        capacity = config["num_fid_samples"]
        if target > capacity:
            raise ValueError(f"Baseline backing file holds at most {capacity} samples")
        indices = baseline_indices(capacity, config["rank0_samples"])
    else:
        backing = output
        capacity = target
        indices = (np.arange(target),)
    return output, backing, checkpoint, decoder, capacity, indices


@torch.inference_mode()
@torch.amp.autocast("cuda", enabled=False)
def sample(tag, target):
    output, backing, checkpoint, decoder, capacity, indices = prepare(tag, target)
    archive = output / "samples.npz"
    completed = output / "sampling.json"
    if archive.is_file() and completed.is_file() and json.loads(completed.read_text())["samples"] == target:
        print(f"{tag}: using completed {target:,} samples", flush=True)
        return
    shape = (capacity, 256, 256, 3)
    raw = backing / "samples.npy"
    paths = [backing / f"progress_rank{rank}.pt" for rank in range(len(indices))]
    if raw.is_file():
        samples = np.lib.format.open_memmap(raw, mode="r+")
    else:
        if tag == "repa" or any(path.exists() for path in paths):
            raise FileNotFoundError(raw)
        samples = np.lib.format.open_memmap(raw, mode="w+", dtype=np.uint8, shape=shape)
    if samples.shape != shape or samples.dtype != np.uint8:
        raise ValueError(f"Unexpected sample array shape or dtype in {raw}")
    states = [torch.load(path, map_location="cpu", weights_only=True) if path.is_file() else None for path in paths]
    offsets = [state["offset"] if state is not None else 0 for state in states]
    if any(not 0 <= offset <= len(rows) for offset, rows in zip(offsets, indices)):
        raise ValueError("A stored sampling offset is outside its index stream")
    limits = [int(matches[-1]) + 1 if len(matches) else 0 for rows in indices
              for matches in (np.flatnonzero(rows < target),)]
    recent = deque(maxlen=8)
    status_path = output / "live_progress.json"
    first_count = sum(int(np.count_nonzero(rows[:offset] < target)) for rows, offset in zip(indices, offsets))
    print(f"{tag}: {first_count:,}/{target:,} saved. GPU 1, eager, batch 128, BF16, CFG 1.0, 250 NFE.", flush=True)

    def record():
        done = sum(int(np.count_nonzero(rows[:offset] < target)) for rows, offset in zip(indices, offsets))
        rate = sum(n for n, _ in recent) / sum(seconds for _, seconds in recent) if recent else None
        write_json(status_path, dict(samples=done, target=target, images_per_second=rate,
                                     eta_seconds=(target - done) / rate if rate else None))
        return done, rate

    record()
    start = perf_counter()
    if any(offset < limit for offset, limit in zip(offsets, limits)):
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Expected one visible BF16-capable GPU")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        model = load_model(checkpoint, device)
        vae = AutoencoderKL.from_pretrained(decoder, local_files_only=True).to(device).eval()
        if vae.config.scaling_factor != 0.18215 or vae.config.get("shift_factor") not in (None, 0):
            raise ValueError(f"Unexpected latent convention in {decoder}")
        forward = torch.amp.autocast("cuda", dtype=torch.bfloat16)(model.forward)
        for rank, (rows, limit, state, path) in enumerate(zip(indices, limits, states, paths)):
            if offsets[rank] >= limit:
                continue
            torch.manual_seed(rank)
            if state is not None:
                torch.cuda.set_rng_state(state["rng"], device)
            earlier_seconds = state["seconds"] if state is not None else 0.0
            stream_start = perf_counter()
            for offset in range(offsets[rank], limit, 128):
                batch_start = perf_counter()
                size = min(128, limit - offset)
                noise = torch.randn(size, 4, 32, 32, device=device)
                labels = torch.randint(0, 1000, (size,), device=device)
                latents = euler_maruyama_sampler(forward, noise, labels, num_steps=250,
                                                  cfg_scale=1.0, heun=False, path_type="linear").float()
                for first in range(0, size, 8):
                    decoded = vae.decode(latents[first:first + 8] / vae.config.scaling_factor).sample
                    if not torch.isfinite(decoded).all():
                        raise RuntimeError("VAE decoder produced non-finite values")
                    pixels = ((decoded + 1) * 127.5).clamp(0, 255).permute(0, 2, 3, 1).to("cpu", torch.uint8).numpy()
                    begin = offset + first
                    samples[rows[begin:begin + len(pixels)]] = pixels
                samples.flush()
                offsets[rank] = offset + size
                state_path = path.with_suffix(".tmp")
                torch.save(dict(offset=offsets[rank], rng=torch.cuda.get_rng_state(device),
                                seconds=earlier_seconds + perf_counter() - stream_start), state_path)
                state_path.replace(path)
                recent.append((int(np.count_nonzero(rows[offset:offset + size] < target)), perf_counter() - batch_start))
                done, rate = record()
                print(f"{tag}: {done:,}/{target:,} saved, {rate:.3f} images/s", flush=True)
    done, _ = record()
    if done != target:
        raise RuntimeError(f"Expected {target} saved samples, found {done}")
    print(f"{tag}: packaging {target:,} images into ADM NPZ", flush=True)
    save_grid(samples, output / "grid16.png", min(target, 16), 4, 256)
    temporary = archive.with_suffix(".npz.part")
    with ZipFile(temporary, "w", allowZip64=True) as bundle:
        with bundle.open("arr_0.npy", "w", force_zip64=True) as member:
            np.lib.format.write_array(member, samples[:target], allow_pickle=False)
    temporary.replace(archive)
    write_json(completed, dict(samples=target, resumed_samples=first_count, batch_size=128, gpu=1,
                               cfg_scale=1.0, num_steps=250, seconds_this_run=perf_counter() - start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("samples", type=int)
    options = parser.parse_args()
    if not 1 <= options.samples <= 50000:
        parser.error("sample count must be within 1–50,000")
    sample(options.model, options.samples)
