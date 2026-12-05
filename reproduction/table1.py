"""ImageNet reconstruction and encoder equivariance on two CUDA ranks."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

import safetensors.torch
from diffusers import AutoencoderKL
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint


# From OpenAI guided-diffusion/guided_diffusion/image_datasets.py.
def center_crop_arr(pil_image, image_size):
    # We are not on a new enough PIL to support the `reducing_gap`
    # argument, which uses BOX downsampling at powers of two first.
    # Thus, we do it by hand to improve downsample quality.
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y : crop_y + image_size, crop_x : crop_x + image_size]


def preprocess(img):
    return torch.from_numpy(center_crop_arr(img, 256).copy()).permute(2, 0, 1)


def load_vae(path, config, device):
    if path.is_dir():
        model = AutoencoderKL.from_pretrained(path, local_files_only=True)
    else:
        # The original LDM kl-f8 archive uses the same inference architecture.
        model = AutoencoderKL.from_config(AutoencoderKL.load_config(config))
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        state = convert_ldm_vae_checkpoint(checkpoint["state_dict"], model.config)
        model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def rotate(x, turns):
    return torch.rot90(x, turns, (-2, -1))


def resize(x, factor, antialias):
    size = tuple(round(dim * factor) for dim in x.shape[-2:])
    return F.interpolate(x, size=size, mode="bicubic", align_corners=False, antialias=antialias)


def to_pixels(tensor):
    return (127.5 * tensor + 128.0).clamp(0, 255).to(torch.uint8)


def as_pil(tensor):
    return Image.fromarray(tensor.cpu().permute(1, 2, 0).numpy())


def make_grid(columns, labels, filenames, path, tile=224):
    canvas = Image.new("RGB", (tile * len(columns), 24 + (tile + 20) * len(filenames)), "white")
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(labels):
        draw.text((col * tile + 5, 5), label, fill="black")
    for row, name in enumerate(filenames):
        top = 24 + row * (tile + 20)
        draw.text((5, top + 3), name, fill="black")
        for col, images in enumerate(columns):
            canvas.paste(images[row].resize((tile, tile), Image.Resampling.BILINEAR), (col * tile, top + 20))
    canvas.save(path)


@torch.inference_mode()
def visualize(dataset, indices, models, device, output, antialias):
    output.mkdir(parents=True, exist_ok=True)
    pixels = torch.stack([dataset[i][0] for i in indices]).to(device)
    filenames = [Path(dataset.samples[i][0]).stem for i in indices]
    x = pixels.float().div(127.5).sub(1)
    latents = [model.encode(x).latent_dist.mode() for model in models]
    pca_columns = [list(map(as_pil, pixels))]
    for latent in latents:
        flattened = latent.permute(0, 2, 3, 1).reshape(-1, latent.shape[1])
        centered = flattened - flattened.mean(0)
        _, vectors = torch.linalg.eigh(centered.T @ centered)
        projected = (centered @ vectors.flip(1)[:, :3]).reshape(3, *latent.shape[-2:], 3)
        lo, hi = torch.quantile(projected.flatten(0, 2), torch.tensor([.01, .99], device=device), dim=0)
        rgb = ((projected - lo) / (hi - lo)).clamp(0, 1).mul(255).byte().permute(0, 3, 1, 2)
        pca_columns.append(list(map(as_pil, rgb)))
    make_grid(pca_columns, ["ImageNet validation", "SD-VAE PCA", "EQ-VAE PCA"], filenames, output / "latent_pca.png")
    for name, transform in [("scale_050", lambda t: resize(t, .5, antialias)), ("rotate_180", lambda t: rotate(t, 2))]:
        transformed_x = transform(x)
        columns = [list(map(as_pil, to_pixels(transformed_x)))]
        for model, latent in zip(models, latents):
            encoded = model.encode(transformed_x).latent_dist.mode()
            for z in (encoded, transform(latent)):
                columns.append(list(map(as_pil, to_pixels(model.decode(z).sample))))
        labels = ["Transformed input", "SD-VAE D(E(Tx))", "SD-VAE D(T E(x))", "EQ-VAE D(E(Tx))", "EQ-VAE D(T E(x))"]
        make_grid(columns, labels, filenames, output / f"{name}.png")


def equivariance(model, x, z, antialias):
    errors = []
    transforms = [lambda t, k=k: rotate(t, k) for k in (1, 2, 3)]
    transforms += [lambda t, s=s: resize(t, s, antialias) for s in (.25, .5, .75)]
    for transform in transforms:
        target = model.encode(transform(x)).latent_dist.mode()
        diff = transform(z) - target
        errors.append(diff.square().flatten(1).sum(1) / target.square().flatten(1).sum(1))
    return torch.stack(errors, dim=1)


@torch.inference_mode()
def evaluate(args, dataset, model, rank, device):
    if not args.equivariance_only:
        from evaluation.calculate_fid import InceptionV3, calculate_frechet_distance
        from evaluation import lpips
        from torchmetrics.functional.image import structural_similarity_index_measure

        inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
        get_ckpt_path = lpips.get_ckpt_path
        lpips.get_ckpt_path = lambda name, root: get_ckpt_path(name, args.lpips_dir, check=True)
        perceptual = lpips.LPIPS().to(device).eval()
    count = len(dataset) if args.limit is None else args.limit
    indices = range(rank, count, dist.get_world_size())
    stats = torch.zeros(10, dtype=torch.float64, device=device)
    generator = torch.Generator(device=device).manual_seed(args.seed + rank)
    progress_path = args.output / f"progress_rank{rank}.pt"
    settings = (str(args.data), str(args.vae), count, args.batch_size, args.antialias,
                args.equivariance_only, args.seed, dist.get_world_size())
    offset = 0
    if progress_path.is_file():
        progress = torch.load(progress_path, weights_only=True)
        if progress["settings"] != settings:
            raise ValueError(f"Evaluation settings differ from {progress_path}")
        stats = progress["stats"].to(device)
        generator.set_state(progress["rng"])
        offset = int(stats[9].item())
    loader = DataLoader(Subset(dataset, indices[offset:]), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=True)
    if not args.equivariance_only:
        mode = "r+" if offset else "w+"
        features = [
            np.lib.format.open_memmap(args.output / f"{kind}_rank{rank}.npy", mode=mode,
                                      dtype=np.float32, shape=(len(indices), 2048))
            for kind in ("input", "reconstruction")
        ]
    for pixels, _ in loader:
        pixels = pixels.to(device, non_blocking=True)
        x = pixels.float().div(127.5).sub(1)
        posterior = model.encode(x).latent_dist
        stats[:6] += equivariance(model, x, posterior.mode(), args.antialias).sum(0, dtype=torch.float64)
        if not args.equivariance_only:
            decoded = model.decode(posterior.sample(generator=generator)).sample
            reconstructed = to_pixels(decoded)
            mse = (pixels.float() - reconstructed.float()).square().flatten(1).mean(1)
            stats[6] += (20 * torch.log10(255 / mse.sqrt())).sum(dtype=torch.float64)
            dims = (1, 2, 3)
            image_range = (x.amax(dims, keepdim=True) - x.amin(dims, keepdim=True)).maximum(
                decoded.amax(dims, keepdim=True) - decoded.amin(dims, keepdim=True)
            )
            stats[7] += structural_similarity_index_measure(
                decoded / image_range, x / image_range, data_range=1.0, reduction="none"
            ).sum(dtype=torch.float64)
            stats[8] += perceptual(decoded, x).sum(dtype=torch.float64)
            for storage, images in zip(features, (pixels, reconstructed)):
                activations = inception(images.float().div(255))[0].flatten(1)
                storage[offset:offset + len(x)] = activations.cpu().numpy()
        offset += len(x)
        stats[9] += len(x)
        if offset == len(indices) or offset % (args.batch_size * 40) == 0:
            if not args.equivariance_only:
                for storage in features:
                    storage.flush()
            tmp = progress_path.with_suffix(".tmp")
            torch.save(dict(settings=settings, stats=stats.cpu(), rng=generator.get_state()), tmp)
            tmp.replace(progress_path)
            print(f"Rank {rank} processed {offset}/{len(indices)}", flush=True)
    dist.reduce(stats, 0)
    if rank == 0:
        assert stats[9].item() == count
        values = (stats[:9] / count).tolist()
        result = dict(n=count, rotation=float(np.mean(values[:3])), scale=float(np.mean(values[3:6])),
                      rotation_by_angle=dict(zip((90, 180, 270), values[:3])),
                      scale_by_factor=dict(zip((.25, .5, .75), values[3:6])),
                      scale_antialias=args.antialias, checkpoint=str(args.vae))
        if not args.equivariance_only:
            moments = []
            for kind in ("input", "reconstruction"):
                data = np.concatenate([np.load(args.output / f"{kind}_rank{i}.npy") for i in range(dist.get_world_size())])
                moments.extend((np.mean(data, axis=0, dtype=np.float64), np.cov(data, rowvar=False)))
            result.update(rfid=float(calculate_frechet_distance(*moments)), psnr=values[6], ssim=values[7], lpips=values[8])
        name = "equivariance.json" if args.equivariance_only else "metrics.json"
        (args.output / name).write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "reproduction/assets/eq-vae")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lpips-dir", type=Path, default=ROOT / "reproduction/assets/metrics/lpips")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--antialias", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--equivariance-only", action="store_true")
    parser.add_argument("--compare-vae", type=Path)
    parser.add_argument("--visualize", type=int, nargs=3, metavar="INDEX")
    args = parser.parse_args()
    dataset = ImageFolder(args.data, transform=preprocess)
    if len(dataset) != 50000 or len(dataset.classes) != 1000:
        parser.error("expected the full ImageNet validation dataset")
    if args.limit is not None and not 2 <= args.limit <= len(dataset):
        parser.error("--limit must be between 2 and 50,000")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.visualize:
        if args.compare_vae is None:
            parser.error("--visualize requires --compare-vae")
        device = torch.device("cuda", 0)
        models = [load_vae(path, args.config, device) for path in (args.vae, args.compare_vae)]
        visualize(dataset, args.visualize, models, device, args.output, args.antialias)
        return
    torch.set_num_threads(2)
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(hours=4))
    model = load_vae(args.vae, args.config, device)
    evaluate(args, dataset, model, rank, device)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
