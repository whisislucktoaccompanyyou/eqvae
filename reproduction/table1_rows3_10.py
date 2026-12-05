"""Evaluate Table 1 rows 3–10 with the small-scale reproduction settings."""
import argparse
from copy import deepcopy
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import IMG_EXTENSIONS, default_loader

from table1 import ROOT, evaluate as reconstruction_metrics, preprocess, to_pixels
from table1_gfid import open_array, progress, save_json, save_state
from models.diffusion import create_diffusion
from models.dit_models import DiT, DiT_models

REPRO = ROOT / "reproduction"
ASSETS = REPRO / "assets"
OUTPUT = REPRO / "results/table1-rows3-10-short"
WEIGHTS = ASSETS / "table1-rows3-10"
MASKGIT_SOURCE = REPRO / "sources/maskgit-v1"
IMAGE_NET = Path("/mnt/diskb6/imagenet")
TRAIN = IMAGE_NET / "imagenet_train"
VAL = IMAGE_NET / "imagenet_val/imagenet-val"
SEED = 42
DEVICE = torch.device("cuda", 0)
BATCH = 128
STEPS = 800
SAMPLES = 2000
DIFFUSION_STEPS = 100
FINETUNE_EPOCHS = 2
FINETUNE_PER_CLASS = 3
TRAIN_PER_CLASS = 12
VAL_PER_CLASS = 1

FAMILIES = {
    "sdxl": ("SDXL-VAE", "连续", "DiT-B/2", (4, 32, 32)),
    "sd3": ("SD3-VAE", "连续", "DiT-B/2", (16, 32, 32)),
    "sd16": ("SD-VAE-16", "连续", "DiT-B/1", (16, 16, 16)),
    "vqgan": ("VQ-GAN", "离散", "MaskGIT", (16, 16)),
}
ROWS = {
    f"{family}-{variant}": (family, variant)
    for family in FAMILIES
    for variant in ("base", "eq")
}
LEGACY_CONFIG = {
    "ch": 128, "out_ch": 3, "ch_mult": [1, 1, 2, 2, 4],
    "num_res_blocks": 2, "attn_resolutions": [16], "dropout": 0.0,
    "in_channels": 3, "resolution": 256,
}
WEIGHT_NAMES = ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin", "model.ckpt")


def weight_files(path):
    files = [path / name for name in (*WEIGHT_NAMES, "config.json") if (path / name).is_file()]
    if not any(item.name in WEIGHT_NAMES for item in files):
        raise FileNotFoundError(f"Missing model weights in {path}")
    if not (path / "model.ckpt").is_file() and not (path / "config.json").is_file():
        raise FileNotFoundError(f"Missing Diffusers config.json in {path}")
    return files


def preflight(weights, source, family=None):
    errors = []
    families = (family,) if family else FAMILIES
    for name in families:
        path = weights / name / "base"
        try:
            weight_files(path)
        except FileNotFoundError as error:
            errors.append(f"{name}: {error}")
        if name in ("sdxl", "sd3") and (path / "model.ckpt").is_file():
            errors.append(f"{name}: provide the model in Diffusers AutoencoderKL format")
    files = (ASSETS / "adm/reference.parallel.npz", ASSETS / "adm/classify_image_graph_def.pb",
             ASSETS / "metrics/lpips/vgg.pth",
             ASSETS / "metrics/torch/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth")
    taming = source / "Network/Taming"
    if any((weights / name / "base/model.ckpt").is_file() for name in ("sd16", "vqgan") if name in families):
        files += (taming / "modules/diffusionmodules/model.py",)
    if "vqgan" in families:
        files += (source / "Network/transformer.py",)
        if (weights / "vqgan/base/model.ckpt").is_file():
            files += (taming / "models/vqgan.py", taming / "modules/vqvae/quantize.py")
    errors.extend(f"Missing {path}" for path in files if not path.is_file())
    errors.extend(f"Missing {path}" for path in (TRAIN, VAL) if not path.is_dir())
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Preflight passed for {', '.join(families)}")


class ImageList(Dataset):
    def __init__(self, root, records):
        self.root = root
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        relative, label = self.records[index]
        return preprocess(default_loader(self.root / relative)), label


def make_manifests(output):
    paths = [output / f"{name}_manifest.json" for name in ("finetune", "train", "val")]
    if all(path.is_file() for path in paths):
        return
    train_classes = sorted(path.name for path in TRAIN.iterdir() if path.is_dir())
    val_classes = sorted(path.name for path in VAL.iterdir() if path.is_dir())
    if len(train_classes) != 1000 or train_classes != val_classes:
        raise ValueError("Expected the same 1,000 ImageNet classes in both splits")

    def names(root, label):
        return sorted(item.name for item in (root / label).iterdir()
                      if item.suffix.lower() in IMG_EXTENSIONS and item.is_file())

    records = [[], [], []]
    rng_finetune, rng_train, rng_val = (random.Random(seed) for seed in (SEED, SEED + 2, SEED + 1))
    for label, directory in enumerate(train_classes):
        pool = names(TRAIN, directory)
        finetune = set(rng_finetune.sample(pool, FINETUNE_PER_CLASS))
        train = rng_train.sample([name for name in pool if name not in finetune], TRAIN_PER_CLASS)
        val = rng_val.sample(names(VAL, directory), VAL_PER_CLASS)
        for images, selected in zip(records, (sorted(finetune), train, val), strict=True):
            images.extend((f"{directory}/{file}", label) for file in selected)
    for path, images in zip(paths, records, strict=True):
        save_json(path, images)


class VQPosterior:
    def __init__(self, encoded):
        self.encoded = encoded

    def mode(self):
        return self.encoded

    def sample(self, generator=None):
        return self.encoded


class VQAdapter:
    def __init__(self, model, diffusers=False):
        self.model = model
        self.diffusers = diffusers

    def encode(self, images):
        if self.diffusers:
            encoded = self.model.encode(images).latents
        else:
            encoded = self.model.quant_conv(self.model.encoder(images))
        return SimpleNamespace(latent_dist=VQPosterior(encoded))

    def decode(self, latents):
        if self.diffusers:
            return self.model.decode(latents)
        vectors, _, _ = self.model.quantize(latents)
        return SimpleNamespace(sample=self.model.decode(vectors))

    def decode_with_loss(self, latents):
        vectors, loss, _ = self.model.quantize(latents.float())
        if self.diffusers:
            decoded = self.model.decode(vectors, force_not_quantize=True).sample
        else:
            decoded = self.model.decode(vectors)
        return decoded, loss.float().mean(), self.model.decoder.conv_out.weight

    def tokens(self, images):
        _, _, info = self.model.quantize(self.encode(images).latent_dist.mode())
        return info[2].reshape(-1, 16, 16)

    def decode_tokens(self, tokens):
        if not self.diffusers:
            return self.model.decode_code(tokens.contiguous())
        vectors = self.model.quantize.get_codebook_entry(tokens.flatten(), (len(tokens), 16, 16, 256))
        return self.model.decode(vectors, force_not_quantize=True).sample


class LegacyKL(torch.nn.Module):
    def __init__(self):
        super().__init__()
        from Network.Taming.modules.diffusionmodules.model import Decoder, Encoder

        config = dict(LEGACY_CONFIG, z_channels=16, double_z=True)
        self.encoder = Encoder(**config)
        self.decoder = Decoder(**config)
        self.quant_conv = torch.nn.Conv2d(32, 32, 1)
        self.post_quant_conv = torch.nn.Conv2d(16, 16, 1)
        self.config = SimpleNamespace(scaling_factor=0.18215, shift_factor=0.0)

    def encode(self, images):
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

        return SimpleNamespace(latent_dist=DiagonalGaussianDistribution(self.quant_conv(self.encoder(images))))

    def decode(self, latents):
        return SimpleNamespace(sample=self.decoder(self.post_quant_conv(latents)))


def load_autoencoder(family, path):
    legacy = path / "model.ckpt"
    if not legacy.is_file():
        from diffusers import AutoencoderKL, VQModel

        model_class = VQModel if family == "vqgan" else AutoencoderKL
        model, loading = model_class.from_pretrained(path, local_files_only=True,
                                                      output_loading_info=True)
        if any(loading[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"{path}: incomplete autoencoder checkpoint: {loading}")
        model.eval().to(DEVICE)
        if family != "vqgan":
            return model
        if model.quantize.embedding.weight.shape != (1024, 256):
            raise ValueError("Expected a 1024 × 256 ImageNet VQ codebook")
        if model.config.lookup_from_codebook:
            raise ValueError("Use a VQModel config with lookup_from_codebook=false")
        return VQAdapter(model, diffusers=True)

    if family == "sd16":
        model = LegacyKL()
    else:
        from Network.Taming.models.vqgan import VQModel

        model = VQModel(ddconfig=dict(LEGACY_CONFIG, z_channels=256, double_z=False),
                        lossconfig=None, n_embed=1024, embed_dim=256)
    payload = torch.load(legacy, map_location="cpu", weights_only=False)
    wanted = model.state_dict()
    state = {key: value for key, value in payload.get("state_dict", payload).items() if key in wanted}
    model.load_state_dict(state, strict=True)
    model.eval().to(DEVICE)
    return VQAdapter(model) if family == "vqgan" else model


def provenance(output, path, data, generator):
    weights = [(str(item), item.stat().st_size, item.stat().st_mtime_ns) for item in weight_files(path)]
    signature = {"weights": [list(weight) for weight in weights], "generator": generator,
                 "manifest_sha256": [hashlib.sha256(item.read_bytes()).hexdigest() for item in data],
                 "seed": SEED}
    marker = output / "provenance.json"
    if marker.is_file() and json.loads(marker.read_text()) != signature:
        raise RuntimeError(f"Inputs differ from saved run at {output}")
    save_json(marker, signature)


def finetune(family, base, output, manifest, smoke):
    from figure5_finetune import BATCH as ae_batch, Images, LEARNING_RATE, choose_transform
    from figure5_finetune import discriminator, perceptual_loss, train_step

    work = output / f"{family}-finetune"
    work.mkdir(parents=True, exist_ok=True)
    provenance(work, base, [manifest], [FINETUNE_EPOCHS, FINETUNE_PER_CLASS, smoke])
    destination = work / "eq"
    if destination.is_dir():
        weight_files(destination)
        return
    torch.manual_seed(SEED)
    model = load_autoencoder(family, base)
    discrete = family == "vqgan"
    module = model.model if discrete else model
    module.train()
    disc = discriminator().train()
    perceptual = perceptual_loss()
    ae_opt, disc_opt = (
        torch.optim.Adam(network.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.9), fused=True)
        for network in (module, disc)
    )
    images = [name for name, _ in json.loads(manifest.read_text())]
    if smoke:
        images = random.Random(SEED).sample(images, ae_batch)
    epochs = 1 if smoke else FINETUNE_EPOCHS
    checkpoint = work / "finetune.pt"
    start = 0
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
        module.load_state_dict(state["model"])
        disc.load_state_dict(state["discriminator"])
        ae_opt.load_state_dict(state["ae_optimizer"])
        disc_opt.load_state_dict(state["disc_optimizer"])
        start = state["epoch"]
        del state
    for epoch in range(start + 1, epochs + 1):
        torch.manual_seed(SEED + epoch)
        rng = random.Random(SEED + epoch)
        loader = DataLoader(Images(TRAIN, images, epoch), batch_size=ae_batch, shuffle=True,
                            generator=torch.Generator().manual_seed(SEED + epoch),
                            num_workers=6, pin_memory=True)
        started = perf_counter()
        for step, batch in enumerate(loader, 1):
            transform = (23 / 32, 1) if smoke else choose_transform(rng)
            loss = train_step(model, disc, perceptual, ae_opt, disc_opt, batch, 1, transform, discrete)
            if step % 25 == 0 or step == len(loader):
                if not torch.isfinite(loss).all():
                    raise RuntimeError(f"{family}: non-finite EQ-VAE losses")
                done = (epoch - 1) * len(images) + step * ae_batch
                progress(output, family, "finetune", done, len(images) * epochs,
                         step * ae_batch / (perf_counter() - started), "images")
        if not smoke:
            save_state(checkpoint, {"epoch": epoch, "model": module.state_dict(),
                                    "discriminator": disc.state_dict(), "ae_optimizer": ae_opt.state_dict(),
                                    "disc_optimizer": disc_opt.state_dict()})
    with TemporaryDirectory(prefix="export-", dir=work) as temp:
        export = Path(temp) / "eq"
        if (base / "model.ckpt").is_file():
            export.mkdir()
            torch.save({"state_dict": module.cpu().state_dict()}, export / "model.ckpt")
        else:
            module.save_pretrained(export)
        export.rename(destination)


def reconstruct(model, output, dataset, path):
    if (output / "metrics.json").is_file():
        return
    from evaluation import lpips

    original = lpips.LPIPS
    weights = torch.load(ASSETS / "metrics/lpips/vgg.pth", map_location="cpu", weights_only=True)

    def verified_lpips():
        metric = original()
        loaded = metric.state_dict()
        if not all(key in loaded and torch.equal(loaded[key], value) for key, value in weights.items()):
            raise RuntimeError("Pretrained LPIPS projection weights did not load")
        return metric

    lpips.LPIPS = verified_lpips
    original_path = lpips.get_ckpt_path
    args = SimpleNamespace(data=VAL, vae=path, lpips_dir=ASSETS / "metrics/lpips", output=output,
                           batch_size=8, workers=6, limit=None, seed=SEED, antialias=False,
                           equivariance_only=False)
    try:
        with TemporaryDirectory(prefix="table1-rendezvous-") as temp:
            rendezvous = (Path(temp) / "nccl").as_uri()
            dist.init_process_group("nccl", init_method=rendezvous, rank=0, world_size=1,
                                    device_id=DEVICE, timeout=timedelta(hours=2))
            try:
                reconstruction_metrics(args, dataset, model, 0, DEVICE)
            finally:
                dist.destroy_process_group()
    finally:
        lpips.LPIPS = original
        lpips.get_ckpt_path = original_path
    result = json.loads((output / "metrics.json").read_text())
    if not all(math.isfinite(result[key]) for key in ("rfid", "rotation", "scale", "psnr", "ssim", "lpips")):
        (output / "metrics.json").unlink()
        raise RuntimeError("Non-finite reconstruction metrics")


@torch.inference_mode()
def encode(row, model, output, dataset, latent_shape, discrete):
    marker = output / "encode.json"
    done = json.loads(marker.read_text())["done"] if marker.is_file() else 0
    latents = open_array(output / "latents.npy", (len(dataset), *latent_shape),
                        np.int16 if discrete else np.float16, done > 0)
    labels = open_array(output / "labels.npy", (len(dataset),), np.int64, done > 0)
    if done == len(dataset):
        return
    from torch.utils.data import Subset

    loader = DataLoader(Subset(dataset, range(done, len(dataset))), batch_size=8,
                        num_workers=6, pin_memory=True)
    begin, initial = perf_counter(), done
    for pixels, classes in loader:
        x = pixels.to(DEVICE, non_blocking=True).float().div_(127.5).sub_(1)
        rng = torch.Generator(device=DEVICE).manual_seed(SEED + done)
        flipped = torch.rand((len(x), 1, 1, 1), device=DEVICE, generator=rng) < 0.5
        x = torch.where(flipped, x.flip(-1), x)
        if discrete:
            values = model.tokens(x)
            if values.min() < 0 or values.max() >= 1024:
                raise RuntimeError("Image codes exceed the VQ-GAN codebook")
        else:
            z = model.encode(x).latent_dist.sample(generator=rng)
            values = (z - (model.config.shift_factor or 0.0)) * model.config.scaling_factor
            if not torch.isfinite(values).all():
                raise RuntimeError("Non-finite VAE latent")
        if values.shape != (len(x), *latent_shape):
            raise ValueError(f"{row}: expected latent shape {(len(x), *latent_shape)}, got {values.shape}")
        last = done + len(x)
        latents[done:last] = values.cpu().numpy()
        labels[done:last] = classes.numpy()
        done = last
        if done % 1024 == 0 or done == len(dataset):
            latents.flush()
            labels.flush()
            save_json(marker, {"done": done})
            progress(output, row, "encode", done, len(dataset), (done - initial) / (perf_counter() - begin), "images")


def make_generator(name, shape):
    if name == "MaskGIT":
        from Network.transformer import MaskTransformer

        model = MaskTransformer(f_factor=16, depth=24, heads=16, codebook_size=1024)
        # The upstream trainer collects attention maps. Training and sampling use only the values.
        import types

        for attention, _ in model.transformer.layers:
            def forward(self, x):
                return self.mha(x, x, x, need_weights=False)

            attention.fn.forward = types.MethodType(forward, attention.fn)
        return model.to(DEVICE)
    channels, size, _ = shape
    if name == "DiT-B/1":
        model = DiT(input_size=size, in_channels=channels, patch_size=1, depth=12,
                    hidden_size=768, num_heads=12, num_classes=1000)
    else:
        model = DiT_models[name](input_size=size, in_channels=channels, num_classes=1000)
    return model.to(DEVICE)


def masked_loss(model, tokens, labels):
    tokens = tokens.long()
    ratio = torch.acos(torch.rand(len(tokens), 1, 1, device=DEVICE)) * (2 / math.pi)
    mask = torch.rand(tokens.shape, device=DEVICE) < ratio
    drop = torch.rand(len(tokens), device=DEVICE) < 0.1
    logits = model(tokens.masked_fill(mask, 1024), labels, drop)
    return F.cross_entropy(logits.flatten(0, 1), tokens.flatten(), label_smoothing=0.1)


def diffusion_loss(diffusion, model, latents, labels):
    times = torch.randint(0, diffusion.num_timesteps, (len(labels),), device=DEVICE)
    return diffusion.training_losses(model, latents.float(), times, {"y": labels})["loss"].mean()


def train_generator(row, output, generator, shape, target, batch, microbatch):
    path = output / "train.pt"
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True) if path.is_file() else None
    completed = saved["step"] if saved is not None else 0
    if completed >= target:
        return
    torch.manual_seed(SEED)
    model = make_generator(generator, shape).train()
    discrete = generator == "MaskGIT"
    ema = None if discrete else deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0 if not discrete else 0.03,
                                  betas=(0.9, 0.96) if discrete else (0.9, 0.999), fused=True)
    if saved is not None:
        model.load_state_dict(saved["model"])
        if ema is not None:
            ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.cuda.set_rng_state(saved["rng"])
        del saved
    data = torch.from_numpy(np.load(output / "latents.npy")).to(DEVICE)
    labels = torch.from_numpy(np.load(output / "labels.npy")).to(DEVICE)
    steps_per_epoch = len(labels) // batch
    diffusion = None if discrete else create_diffusion(timestep_respacing="")
    parameters = [p for p in model.parameters() if p.requires_grad]
    averages = [p for p, src in zip(ema.parameters(), model.parameters(), strict=True)
                if src.requires_grad] if ema is not None else []
    epoch = -1
    accumulated = torch.zeros((), device=DEVICE)
    start, logged = perf_counter(), completed
    for step in range(completed + 1, target + 1):
        epoch_now, position = divmod(step - 1, steps_per_epoch)
        if epoch != epoch_now:
            epoch = epoch_now
            rng = torch.Generator(device=DEVICE).manual_seed(SEED + epoch)
            order = torch.randperm(len(labels), generator=rng, device=DEVICE)
        indices = order[position * batch:(position + 1) * batch]
        optimizer.zero_grad(set_to_none=True)
        for part in indices.split(microbatch):
            x, y = data[part], labels[part]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = masked_loss(model, x, y) if discrete else diffusion_loss(diffusion, model, x, y)
                loss = loss * (len(part) / batch)
            loss.backward()
            accumulated += loss.detach()
        if discrete:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(averages, parameters, 0.0001)
        if step % 50 == 0 or step == target:
            mean = accumulated.item() / (step - logged)
            if not math.isfinite(mean):
                raise RuntimeError(f"{row}: non-finite generator loss")
            now = perf_counter()
            rate = (step - logged) / (now - start)
            progress(output, row, "train", step, target, rate, "steps", f"  loss={mean:.5f}")
            start, logged = now, step
            accumulated.zero_()
        if step % 400 == 0 or step == target:
            save_state(path, {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                              "ema": ema.state_dict() if ema is not None else None,
                              "rng": torch.cuda.get_rng_state()})
    return rate


def maskgit_generate(model, labels):
    codes = torch.full((len(labels), 256), 1024, device=DEVICE, dtype=torch.long)
    drop = torch.zeros_like(labels, dtype=torch.bool)
    for step in range(1, 13):
        mask = codes == 1024
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(codes.reshape(-1, 16, 16), labels, drop)[:, :, :1024].float()
        probs = logits.softmax(dim=-1)
        draws = torch.multinomial(probs.flatten(0, 1), 1).reshape_as(codes)
        confidence = probs.gather(-1, draws.unsqueeze(-1)).squeeze(-1).log()
        temperature = 4.5 * (1 - step / 12)
        noise = -torch.empty_like(confidence).exponential_().log()
        confidence = (confidence + temperature * noise).masked_fill(~mask, math.inf)
        remaining = math.floor(256 * math.cos(math.pi * step / 24))
        order = confidence.argsort(dim=1)
        keep = torch.zeros_like(mask)
        keep.scatter_(1, order[:, :remaining], True)
        codes = torch.where(mask & ~keep, draws, codes)
    if (codes == 1024).any():
        raise RuntimeError("MaskGIT left masked image tokens")
    return codes.reshape(-1, 16, 16)


@torch.inference_mode()
def generate(row, output, vae, name, shape, count, sampling_steps, sample_weights):
    path = output / "sample.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True) if path.is_file() else None
    done = saved["done"] if saved else 0
    images = open_array(output / "samples.npy", (count, 256, 256, 3), np.uint8, done > 0)
    if done == count:
        return
    model = make_generator(name, shape).eval()
    params = torch.load(output / "train.pt", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(params["ema"] if sample_weights == "ema" and params["ema"] is not None
                          else params["model"])
    del params
    torch.manual_seed(SEED)
    if saved:
        torch.cuda.set_rng_state(saved["rng"])
    discrete = name == "MaskGIT"
    diffusion = None if discrete else create_diffusion(str(sampling_steps))
    start, initial = perf_counter(), done
    while done < count:
        size = min(16 if discrete else 48, count - done)
        labels = torch.arange(done, done + size, device=DEVICE) % 1000
        if discrete:
            latents = maskgit_generate(model, labels)
        else:
            noise = torch.randn(size, *shape, device=DEVICE)

            def forward(x, timestep, y):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    return model(x, timestep, y).float()

            latents = diffusion.p_sample_loop(forward, noise.shape, noise, clip_denoised=False,
                                              model_kwargs={"y": labels}, device=DEVICE)
        for index, chunk in enumerate(latents.split(8)):
            if discrete:
                decoded = vae.decode_tokens(chunk)
            else:
                raw = chunk / vae.config.scaling_factor + (vae.config.shift_factor or 0.0)
                decoded = vae.decode(raw).sample
            if decoded.shape[1:] != (3, 256, 256) or not torch.isfinite(decoded).all():
                raise RuntimeError(f"{row}: invalid decoded images")
            offset = done + index * 8
            images[offset:offset + len(chunk)] = to_pixels(decoded).permute(0, 2, 3, 1).cpu().numpy()
        images.flush()
        done += size
        save_state(path, {"done": done, "rng": torch.cuda.get_rng_state()})
        progress(output, row, "sample", done, count, (done - initial) / (perf_counter() - start), "images")


def measure_gfid(row, output, generator, count, steps, sampling_steps, sample_weights):
    metrics = output / "gfid.json"
    if metrics.is_file():
        return
    import tensorflow.compat.v1 as tf

    sys.path.insert(0, str(REPRO / "sources/guided-diffusion/evaluations"))
    from evaluator import Evaluator, FIDStatistics

    images = np.load(output / "samples.npy", mmap_mode="r")
    complete = torch.load(output / "sample.pt", map_location="cpu", weights_only=True)["done"]
    if complete != count or images.shape != (count, 256, 256, 3) or images.dtype != np.uint8:
        raise ValueError(f"{row}: unexpected ADM input shape or dtype")
    os.chdir(ASSETS / "adm")
    config = tf.ConfigProto(allow_soft_placement=True)
    config.gpu_options.allow_growth = True
    with np.load("reference.parallel.npz") as reference, tf.Session(config=config) as session:
        evaluator = Evaluator(session, batch_size=32)
        evaluator.warmup()
        batches = (images[i:i + evaluator.batch_size] for i in range(0, count, evaluator.batch_size))
        activations, _ = evaluator.compute_activations(batches)
        actual = evaluator.compute_statistics(activations)
        gfid = float(actual.frechet_distance(FIDStatistics(reference["mu"], reference["sigma"])))
    if not math.isfinite(gfid):
        raise RuntimeError(f"{row}: non-finite gFID")
    save_json(metrics, {"gfid": gfid, "n": count, "steps": steps, "generator": generator,
                        "sampling_steps": sampling_steps, "sample_weights": sample_weights, "cfg_scale": 1.0})
    print(f"{row} gFID {gfid:.4f}, generated={count}")


def render(output):
    lines = [
        "# 表 1 · 本地实验结果", "",
        "| 类型 | 自编码器 | rFID ↓ | gFID ↓ | R(θ) ↓ | S(s) ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, name in (("sd", "SD-VAE"), ("eq", "SD-VAE + EQ-VAE")):
        record = json.loads((REPRO / f"results/table1-{variant}/metrics.json").read_text())
        lines.append(table_line("连续", name, record, "待补录"))
    pending = []
    for row, (family, variant) in ROWS.items():
        name, kind, generator, _ = FAMILIES[family]
        name += " + EQ-VAE" if variant == "eq" else ""
        if not all((output / row / file).is_file() for file in ("metrics.json", "gfid.json")):
            pending.append(row)
            lines.append("| " + " | ".join([kind, name, *(["待评测"] * 7)]) + " |")
            continue
        record = json.loads((output / row / "metrics.json").read_text())
        gfid = json.loads((output / row / "gfid.json").read_text())
        sampling_steps = 12 if generator == "MaskGIT" else DIFFUSION_STEPS
        if (record["n"], gfid["n"], gfid["steps"], gfid["generator"], gfid["sampling_steps"]) != (
            1000 * VAL_PER_CLASS, SAMPLES, STEPS, generator, sampling_steps
        ):
            raise ValueError(f"{row}: metrics do not match the formal experiment")
        lines.append(table_line(kind, name, record, f'{gfid["gfid"]:.4f}'))
    lines.extend(["", "第 1–2 行沿用 50,000 张验证图的既有结果。"
                  f"第 3–10 行各用 {1000 * VAL_PER_CLASS:,} 张验证图。"
                  f"生成模型使用 {1000 * TRAIN_PER_CLASS:,} 张训练图，批大小 {BATCH}，"
                  f"各训 {STEPS:,} 步并生成 {SAMPLES:,} 张图计算 gFID-2K。"
                  f"DiT 采样 {DIFFUSION_STEPS} 步，MaskGIT 迭代 12 轮，均使用训练结束权重。"
                  f"EQ-VAE 使用 {1000 * FINETUNE_PER_CLASS:,} 张训练图，各微调 {FINETUNE_EPOCHS} 轮。", ""])
    path = output / "table1_results.md"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(path)
    print(f"Saved results to {path}")
    if not pending:
        save_json(output / "complete.json", {"rows": list(ROWS)})


def table_line(kind, name, record, gfid):
    values = [f'{record["rfid"]:.4f}', gfid]
    values.extend(f"{record[key]:.4f}" for key in ("rotation", "scale", "psnr", "ssim", "lpips"))
    return "| " + " | ".join([kind, name, *values]) + " |"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "manifests", "finetune", "reconstruct", "encode",
                                          "train", "sample", "adm", "render"))
    parser.add_argument("--row", choices=ROWS)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS)
    parser.add_argument("--maskgit-source", type=Path, default=MASKGIT_SOURCE)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    weights = args.weights_dir.resolve()
    source = args.maskgit_source.resolve()
    if args.stage == "preflight":
        preflight(weights, source, args.family)
        return
    output.mkdir(parents=True, exist_ok=True)
    if args.stage == "manifests":
        make_manifests(output)
        return
    if args.stage == "render":
        render(output)
        return
    if torch.cuda.device_count() != 1:
        parser.error("exactly one physical GPU must be exposed")
    torch.set_num_threads(2)
    torch.cuda.set_device(DEVICE)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sys.path.insert(0, str(source))
    if args.stage == "finetune":
        if args.family is None:
            parser.error("finetune requires --family")
        finetune(args.family, weights / args.family / "base", output,
                 output / "finetune_manifest.json", args.smoke)
        return
    if args.row is None:
        parser.error("this stage requires --row")
    family, variant = ROWS[args.row]
    _, _, generator, shape = FAMILIES[family]
    discrete = generator == "MaskGIT"
    row_dir = output / args.row
    row_dir.mkdir(exist_ok=True)
    path = weights / family / variant if variant == "base" else output / f"{family}-finetune/eq"
    manifests = [output / f"{name}_manifest.json" for name in ("train", "val")]
    steps, count = (2, 16) if args.smoke else (STEPS, SAMPLES)
    batch = 16 if args.smoke else BATCH
    microbatch = 8 if discrete or args.smoke else 32
    sampling_steps = 12 if discrete else (5 if args.smoke else DIFFUSION_STEPS)
    sample_weights = "ema" if args.smoke else "online"
    settings = [generator, steps, count, batch, microbatch, sampling_steps]
    if not args.smoke:
        settings.append(sample_weights)
    provenance(row_dir, path, manifests, settings)

    if args.stage in ("reconstruct", "encode", "sample"):
        vae = load_autoencoder(family, path)
    if args.stage == "reconstruct":
        records = json.loads(manifests[1].read_text())
        if args.smoke:
            records = random.Random(SEED).sample(records, 32)
        reconstruct(vae, row_dir, ImageList(VAL, records), path)
    elif args.stage == "encode":
        records = json.loads(manifests[0].read_text())
        if args.smoke:
            records = random.Random(SEED).sample(records, 32)
        encode(args.row, vae, row_dir, ImageList(TRAIN, records), shape, discrete)
    elif args.stage == "train":
        if not args.smoke and not (row_dir / "train.pt").is_file():
            # Time the same update and batch size used by the formal run.
            train_generator(args.row, row_dir, generator, shape, 10, batch, microbatch)
        train_generator(args.row, row_dir, generator, shape, steps, batch, microbatch)
    elif args.stage == "sample":
        generate(args.row, row_dir, vae, generator, shape, count, sampling_steps, sample_weights)
    else:
        measure_gfid(args.row, row_dir, generator, count, steps, sampling_steps, sample_weights)


if __name__ == "__main__":
    main()
