"""Dual-GPU unguided SiT-XL/2 sampling with the official REPA SDE sampler."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
from time import perf_counter, time
from zipfile import ZipFile

import numpy as np
from PIL import Image
import safetensors.torch
import torch
import torch.distributed as dist
from diffusers import AutoencoderKL

sys.path.insert(0, str(Path(__file__).resolve().parent / "sources/REPA"))
from models.sit import SiT_models
from samplers import euler_maruyama_sampler
from utils import load_legacy_checkpoints


def load_model(path, device):
    # The 1M training archive may contain optimizer state and argparse.Namespace.
    checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    state = checkpoint.get("ema", checkpoint)
    if "x_embedder.proj.weight" not in state:
        raise ValueError("Expected an EMA or bare REPA SiT state dictionary")
    if any(key.startswith("decoder_blocks.") for key in state):
        state = load_legacy_checkpoints(state, encoder_depth=8)
    with torch.device("meta"):
        model = SiT_models["SiT-XL/2"](input_size=32, num_classes=1000, use_cfg=True,
                                       z_dims=[768], encoder_depth=8, fused_attn=True, qk_norm=False)
    model.load_state_dict(state, strict=True, assign=True)
    # The projector is supervised only during training. Its output is unused by the SDE sampler.
    model.projectors = torch.nn.ModuleList()
    return model.eval().to(device)


def save_grid(samples, path, count, columns, tile):
    spacing = 3
    rows = (count + columns - 1) // columns
    canvas = Image.new("RGB", (columns * (tile + spacing) - spacing, rows * (tile + spacing) - spacing), "white")
    for i in range(count):
        image = Image.fromarray(samples[i]).resize((tile, tile), Image.Resampling.LANCZOS)
        canvas.paste(image, ((i % columns) * (tile + spacing), (i // columns) * (tile + spacing)))
    canvas.save(path)


@torch.inference_mode()
@torch.amp.autocast("cuda", enabled=False)
def generate(args, device, rank, world):
    setup_start = perf_counter()
    model = load_model(args.ckpt, device)
    vae = AutoencoderKL.from_pretrained(args.vae, local_files_only=True).to(device).eval()
    if vae.config.scaling_factor != 0.18215 or vae.config.get("shift_factor") not in (None, 0):
        raise ValueError(f"Unexpected VAE latent convention in {args.vae}")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    array_path = out / "samples.npy"
    count = args.num_fid_samples
    rank0_total = args.rank0_samples or count // world
    # Keep the upstream interleaving for the saved prefix. Rank 1 can also
    # generate the tail of rank 0's share when the two GPUs have unequal load.
    indices = list(range(rank, count, world))
    if rank == 0:
        indices = indices[:rank0_total]
    else:
        indices.extend(range(rank0_total * world, count, world))
    settings = vars(args).copy()
    settings = {name: str(value) if isinstance(value, Path) else value for name, value in settings.items()}
    settings.update(world_size=world)
    specification = out / "sampling_config.json"
    if rank == 0:
        if specification.exists():
            original = json.loads(specification.read_text())
            original_rank0_total = original.pop("rank0_samples", None) or count // world
            launch_settings = {"rank0_samples", "per_proc_batch_size", "rank0_batch_size", "compile_model"}
            if {key: value for key, value in original.items() if key not in launch_settings} != {
                key: value for key, value in settings.items() if key not in launch_settings
            }:
                raise ValueError(f"Sampling arguments differ from the run in {out}")
            if not array_path.exists():
                raise FileNotFoundError(array_path)
            if rank0_total != original_rank0_total:
                progress_paths = [out / f"progress_rank{i}.pt" for i in range(world)]
                offsets = [torch.load(path, weights_only=True)["offset"] if path.exists() else 0
                           for path in progress_paths]
                if offsets[0] > rank0_total or offsets[1] > count // world:
                    raise ValueError("New GPU split would reassign indices already generated")
        else:
            samples = np.lib.format.open_memmap(array_path, mode="w+", dtype=np.uint8, shape=(count, 256, 256, 3))
            del samples
        temporary = specification.with_suffix(".tmp")
        temporary.write_text(json.dumps(settings) + "\n")
        temporary.replace(specification)
    dist.barrier()
    samples = np.lib.format.open_memmap(array_path, mode="r+")
    use_bf16 = args.precision == "bf16"
    if use_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This device does not support bf16")
    local_count = len(indices)
    batch_size = (args.rank0_batch_size if rank == 0 else None) or args.per_proc_batch_size
    print(f"Rank {rank} CUDA worker PID {os.getpid()}, assigned {local_count} samples, batch {batch_size}", flush=True)
    torch.manual_seed(args.seed * world + rank)
    resume_path = out / f"progress_rank{rank}.pt"
    first_offset = 0
    earlier_seconds = 0.0
    if resume_path.exists():
        progress = torch.load(resume_path, weights_only=True)
        first_offset = progress["offset"]
        earlier_seconds = progress["seconds"]
        torch.cuda.set_rng_state(progress["rng"], device)
        print(f"Rank {rank} resuming at {first_offset}/{local_count}", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    autocast = torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)
    forward = autocast(model.forward)
    if count == 256:
        warmup_x = torch.linspace(-1, 1, batch_size * 4 * 32 * 32, device=device).reshape(batch_size, 4, 32, 32)
        warmup_t = torch.linspace(.04, 1, batch_size, device=device)
        warmup_y = torch.arange(batch_size, device=device) % 1000
        reference = forward(warmup_x, warmup_t, y=warmup_y)[0]
        if args.compile_model:
            forward = autocast(torch.compile(model, dynamic=False))
            prediction = forward(warmup_x, warmup_t, y=warmup_y)[0]
            difference = (prediction.float() - reference.float()).abs()
            if not torch.isfinite(prediction).all():
                raise RuntimeError("Compiled SiT forward produced non-finite values")
            print(f"Rank {rank} compile warmup: mean abs diff {difference.mean().item():.6f}, "
                  f"max {difference.max().item():.6f}", flush=True)
        del reference, warmup_x, warmup_t, warmup_y
    elif args.compile_model:
        forward = autocast(torch.compile(model, dynamic=False))
    torch.cuda.synchronize(device)
    dist.barrier()
    start = perf_counter()
    start_epoch = time()
    elapsed_last = start
    for offset in range(first_offset, local_count, batch_size):
        size = min(batch_size, local_count - offset)
        noise = torch.randn(size, 4, 32, 32, device=device)
        classes = torch.randint(0, 1000, (size,), device=device)
        latent = euler_maruyama_sampler(forward, noise, classes, num_steps=args.num_steps, heun=False,
                                        cfg_scale=args.cfg_scale, path_type="linear").float()
        for first in range(0, size, args.decode_batch_size):
            z = latent[first:first + args.decode_batch_size]
            decoded = vae.decode(z / vae.config.scaling_factor).sample
            if not torch.isfinite(decoded).all():
                raise RuntimeError("VAE decoder produced non-finite values")
            pixels = ((decoded + 1) * 127.5).clamp(0, 255).permute(0, 2, 3, 1).to("cpu", torch.uint8).numpy()
            begin = offset + first
            samples[indices[begin:begin + len(pixels)]] = pixels
        done = offset + size
        elapsed = perf_counter()
        if count == 50000:
            samples.flush()
            progress = dict(offset=done, rng=torch.cuda.get_rng_state(device), seconds=earlier_seconds + elapsed - start)
            temporary = resume_path.with_suffix(".tmp")
            torch.save(progress, temporary)
            temporary.replace(resume_path)
        if done == local_count or elapsed - elapsed_last >= 30:
            print(f"Rank {rank} sampled {done}/{local_count} in {earlier_seconds + elapsed - start:.1f}s", flush=True)
            elapsed_last = elapsed
    samples.flush()
    active_seconds = torch.tensor(perf_counter() - start, dtype=torch.float64, device=device)
    rank_times = [torch.empty_like(active_seconds) for _ in range(world)]
    dist.all_gather(rank_times, active_seconds)
    duration = torch.tensor(earlier_seconds + perf_counter() - start, dtype=torch.float64, device=device)
    dist.reduce(duration, 0, op=dist.ReduceOp.MAX)
    memory = torch.tensor(torch.cuda.max_memory_reserved(device) / 2**30, device=device)
    dist.reduce(memory, 0, op=dist.ReduceOp.MAX)
    if rank == 0:
        duration = duration.item()
        active_by_rank = [t.item() for t in rank_times]
        metrics = dict(samples=count, seconds=duration, images_per_second=count / duration,
                       peak_reserved_gib=memory.item(), per_proc_batch_size=args.per_proc_batch_size,
                       rank0_samples=rank0_total, rank1_samples=count - rank0_total,
                       num_steps=args.num_steps, precision=args.precision, cfg_scale=args.cfg_scale,
                       compile_model=args.compile_model, tf32=torch.backends.cuda.matmul.allow_tf32,
                       rank0_batch_size=args.rank0_batch_size or args.per_proc_batch_size,
                       active_seconds_by_rank=active_by_rank,
                       sample_start_epoch=start_epoch, sample_end_epoch=start_epoch + max(active_by_rank),
                       setup_seconds=start - setup_start,
                       scaling_factor=vae.config.scaling_factor, ckpt=str(args.ckpt), vae=str(args.vae))
        print(json.dumps(metrics, indent=2), flush=True)
        save_grid(samples, out / "grid16.png", min(count, 16), 4, 256)
        if count <= 256:
            save_grid(samples, out / "smoke_grid.png", count, 8, 144)
        else:
            temp = out / "samples.npz.part"
            with ZipFile(temp, "w", allowZip64=True) as archive:
                archive.write(array_path, "arr_0.npy")
            temp.rename(out / "samples.npz")
        (out / "sampling.json").write_text(json.dumps(metrics, indent=2) + "\n")
    dist.barrier()
    del samples
    if rank == 0 and count > 256:
        array_path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-proc-batch-size", type=int, default=64)
    parser.add_argument("--decode-batch-size", type=int, default=8)
    parser.add_argument("--rank0-batch-size", type=int)
    parser.add_argument("--num-fid-samples", type=int, choices=(64, 96, 128, 256, 50000), required=True)
    parser.add_argument("--rank0-samples", type=int)
    parser.add_argument("--num-steps", type=int, default=250)
    parser.add_argument("--cfg-scale", type=float, choices=(1.0,), required=True)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.per_proc_batch_size, args.decode_batch_size, args.num_steps) < 1:
        parser.error("batch sizes and number of steps must be positive")
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size not in (1, 2) or world_size == 1 and args.num_fid_samples != 256:
        parser.error("use two local CUDA ranks, or one for a 256-image benchmark")
    if args.rank0_batch_size is not None and args.rank0_batch_size < 1:
        parser.error("--rank0-batch-size must be positive")
    if args.rank0_samples is not None and (world_size != 2 or not 1 <= args.rank0_samples <= args.num_fid_samples // 2):
        parser.error("--rank0-samples requires two GPUs and a count in [1, num-fid-samples/2]")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(days=3))
    try:
        generate(args, device, dist.get_rank(), dist.get_world_size())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
