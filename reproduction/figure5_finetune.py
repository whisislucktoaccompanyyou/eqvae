"""Fine-tune SD-VAE with EQ-VAE on a fixed ImageNet subset for Figure 5."""
import argparse
from collections import Counter, deque
from datetime import datetime, timedelta
import json
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from zoneinfo import ZoneInfo

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets.folder import IMG_EXTENSIONS, default_loader

from table1 import ROOT, equivariance, load_vae, preprocess, resize, rotate
from evaluation import lpips

REPRO = ROOT / "reproduction"
ASSETS = REPRO / "assets"
IMAGENET = Path("/mnt/diskb6/imagenet")
TRAIN = IMAGENET / "imagenet_train"
VALIDATION = IMAGENET / "imagenet_val/imagenet-val"
OUTPUT = REPRO / "results/figure5-imagenet-6000"
DEVICE = torch.device("cuda", 0)
SEED = 42
EPOCHS = 5
BATCH = 10
LEARNING_RATE = 4.5e-5
TZ = ZoneInfo("Asia/Shanghai")


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_manifest(root, count, seed, file):
    if file.is_file():
        manifest = json.loads(file.read_text())
    else:
        rng = random.Random(seed)
        classes = sorted(p for p in root.iterdir() if p.is_dir())
        images = []
        for folder in classes:
            names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS)
            images.extend(f"{folder.name}/{name}" for name in rng.sample(names, count))
        manifest = {"root": str(root), "seed": seed, "per_class": count, "images": images}
        save_json(file, manifest)
    if (manifest["root"], manifest["seed"], manifest["per_class"]) != (str(root), seed, count):
        raise ValueError(f"Existing manifest uses different settings: {file}")
    images = manifest["images"]
    counts = Counter(Path(image).parent.name for image in images)
    if len(counts) != 1000 or set(counts.values()) != {count} or len(set(images)) != len(images):
        raise ValueError(f"Expected {count} unique images in each of 1,000 classes")
    return images


class Images(Dataset):
    def __init__(self, root, images, epoch=None):
        self.root = root
        self.images = images
        self.epoch = epoch

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = default_loader(self.root / self.images[index])
        if self.epoch is not None:
            rng = random.Random(SEED + self.epoch * len(self.images) + index)
            size = max(1, int(min(image.size) * rng.uniform(0.5, 1.0)))
            left = rng.randrange(image.width - size + 1)
            top = rng.randrange(image.height - size + 1)
            image = image.crop((left, top, left + size, top + size))
        return preprocess(image)


def perceptual_loss():
    original = lpips.get_ckpt_path
    weight_path = original("vgg_lpips", ASSETS / "metrics/lpips", check=True)
    lpips.get_ckpt_path = lambda name, root: weight_path
    try:
        # Keep the layer indices used by the published LPIPS weights.
        # Evaluation mode disables dropout during both training and validation.
        loss = lpips.LPIPS()
    finally:
        lpips.get_ckpt_path = original
    expected = torch.load(weight_path, map_location="cpu", weights_only=True)
    loaded = loss.state_dict()
    for key, tensor in expected.items():
        if key not in loaded or not torch.equal(loaded[key], tensor):
            raise RuntimeError(f"Pretrained LPIPS weight did not load: {key}")
    return loss.eval().to(DEVICE)


def discriminator():
    layers = []
    for cin, cout, stride in ((3, 64, 2), (64, 128, 2), (128, 256, 2),
                              (256, 512, 1), (512, 1, 1)):
        layers.append(nn.Conv2d(cin, cout, 4, stride, 1, bias=cin == 3 or cout == 1))
        if cout != 1:
            if cin != 3:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.LeakyReLU(0.2))
    model = nn.Sequential(*layers).to(DEVICE)
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            nn.init.normal_(layer.weight, 0.0, 0.02)
        elif isinstance(layer, nn.BatchNorm2d):
            nn.init.normal_(layer.weight, 1.0, 0.02)
            nn.init.zeros_(layer.bias)
    return model


def checkpoint(output, epoch):
    return output / f"epoch-{epoch:02d}"


def save_vae(model, output, epoch):
    destination = checkpoint(output, epoch)
    temporary = destination.with_suffix(".part")
    if temporary.exists():
        shutil.rmtree(temporary)
    model.save_pretrained(temporary)
    if destination.exists():
        shutil.rmtree(destination)
    temporary.replace(destination)


def setup_train(output):
    resume = output / "resume.pt"
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume.is_file() else None
    start = state["epoch"] if state is not None else 0
    config = ASSETS / "eq-vae"
    source = checkpoint(output, start) if state is not None else ASSETS / "kl-f8/model.ckpt"
    model = load_vae(source, config, DEVICE).train()
    disc = discriminator().train()
    ae_opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.9), fused=True)
    disc_opt = torch.optim.Adam(disc.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.9), fused=True)
    if state is None:
        save_vae(model, output, 0)
    else:
        disc.load_state_dict(state["discriminator"])
        ae_opt.load_state_dict(state["ae_optimizer"])
        disc_opt.load_state_dict(state["disc_optimizer"])
    return start, model, disc, ae_opt, disc_opt


def accumulate(model, disc, perceptual, images, transform, quantized=False):
    factor, turns = transform
    x = images.to(DEVICE, non_blocking=True).float().div_(127.5).sub_(1)
    disc.requires_grad_(False)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        posterior = model.encode(x).latent_dist
        latent = posterior.sample()
        if turns:
            latent = rotate(resize(latent, factor, False), turns)
        if quantized:
            reconstruction, regularizer, last = model.decode_with_loss(latent)
        else:
            reconstruction = model.decode(latent).sample
            last = model.decoder.conv_out.weight
        target = x
        if turns:
            # The latent resize rounds to whole cells. Match the decoded pixel grid.
            decoded_size = reconstruction.shape[-2:]
            if turns % 2:
                decoded_size = decoded_size[::-1]
            target = rotate(F.interpolate(x, size=decoded_size, mode="bicubic", align_corners=False), turns)
        if not quantized:
            regularizer = 1e-6 * posterior.kl().float().mean() / target[0].numel()
        rec_loss = (target - reconstruction.float()).abs().mean(dim=(1, 2, 3))
        rec_loss = rec_loss + perceptual(reconstruction, target).float().flatten()
        nll = rec_loss.mean()
        gan = -disc(reconstruction).float().mean()
        nll_grad = torch.autograd.grad(nll, last, retain_graph=True)[0]
        gan_grad = torch.autograd.grad(gan, last, retain_graph=True)[0]
        weight = (nll_grad.norm() / (gan_grad.norm() + 1e-4)).clamp(0, 1e4).detach() * 0.5
        ae_loss = nll + regularizer + weight * gan
    ratio = len(images) / BATCH
    (ae_loss * ratio).backward()
    disc.requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        real = disc(target).float()
        fake = disc(reconstruction.detach()).float()
        disc_loss = ((1 - real).relu().mean() + (1 + fake).relu().mean()) / 2
    (disc_loss * ratio).backward()
    return nll.detach() * ratio, disc_loss.detach() * ratio


def choose_transform(rng):
    if rng.random() < 0.5:
        return rng.randrange(8, 32) / 32, rng.choice((1, 2, 3))
    return 1.0, 0


def train_step(model, disc, perceptual, ae_opt, disc_opt, batch, microbatch, transform, quantized=False):
    ae_opt.zero_grad(set_to_none=True)
    disc_opt.zero_grad(set_to_none=True)
    losses = torch.zeros(2, device=DEVICE)
    for part in batch.split(microbatch):
        losses += torch.stack(accumulate(model, disc, perceptual, part, transform, quantized))
    ae_opt.step()
    disc_opt.step()
    return losses


def train(output, images, microbatch):
    if (output / "training_complete.json").is_file():
        print("Training checkpoints for epochs 0–5 already saved")
        return
    torch.manual_seed(SEED)
    start, model, disc, ae_opt, disc_opt = setup_train(output)
    perceptual = perceptual_loss()
    torch.cuda.reset_peak_memory_stats()
    total = len(images) * EPOCHS
    rates = deque(maxlen=8)
    run_started = perf_counter()
    for epoch in range(start + 1, EPOCHS + 1):
        epoch_started = perf_counter()
        torch.manual_seed(SEED + epoch)
        rng = random.Random(SEED + epoch)
        batches = DataLoader(Images(TRAIN, images, epoch), batch_size=BATCH, shuffle=True,
                             generator=torch.Generator().manual_seed(SEED + epoch),
                             num_workers=8, pin_memory=True)
        loss_sum = torch.zeros(2, device=DEVICE)
        reported = 0
        segment_started = perf_counter()
        for step, batch in enumerate(batches, 1):
            loss_sum += train_step(model, disc, perceptual, ae_opt, disc_opt, batch,
                                   microbatch, choose_transform(rng))
            if step % 25 == 0 or step == len(batches):
                if not torch.isfinite(loss_sum).all():
                    raise RuntimeError(f"Non-finite training loss in epoch {epoch} step {step}")
                losses = loss_sum.tolist()
                done = (epoch - 1) * len(images) + step * BATCH
                now = perf_counter()
                rates.append(((step - reported) * BATCH, now - segment_started))
                rate = sum(count for count, _ in rates) / sum(seconds for _, seconds in rates)
                finish = datetime.now(TZ) + timedelta(seconds=(total - done) / rate)
                print(f"epoch {epoch}/{EPOCHS}  step {step}/{len(batches)}  "
                      f"processed {done:,}/{total:,}  {rate:.1f} img/s  "
                      f"recon={losses[0]/step:.5f}  disc={losses[1]/step:.5f}  "
                      f"peak reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB  "
                      f"ETA {finish:%m-%d %H:%M:%S %Z}")
                reported, segment_started = step, now
        save_vae(model, output, epoch)
        temporary = output / "resume.tmp"
        torch.save({"epoch": epoch, "discriminator": disc.state_dict(),
                    "ae_optimizer": ae_opt.state_dict(), "disc_optimizer": disc_opt.state_dict()}, temporary)
        temporary.replace(output / "resume.pt")
        save_json(output / f"epoch-{epoch:02d}-training.json",
                  {"epoch": epoch, "images": len(images), "optimizer_updates": len(batches),
                   "reconstruction_loss": losses[0] / len(batches),
                   "discriminator_loss": losses[1] / len(batches),
                   "elapsed_seconds": perf_counter() - epoch_started})
        print(f"Saved epoch {epoch}: {checkpoint(output, epoch)}")
    save_json(output / "training_complete.json",
              {"epochs": EPOCHS, "training_images": len(images), "images_per_class": 6,
               "effective_batch": BATCH, "microbatch": microbatch, "learning_rate": LEARNING_RATE,
               "seed": SEED, "elapsed_seconds_this_invocation": perf_counter() - run_started})


@torch.inference_mode()
def validation_totals(model, perceptual, batches):
    stats = torch.zeros(4, device=DEVICE, dtype=torch.float64)
    for images_batch in batches:
        x = images_batch.to(DEVICE, non_blocking=True).float().div_(127.5).sub_(1)
        z = model.encode(x).latent_dist.mode()
        errors = equivariance(model, x, z, False)
        rec = model.decode(z).sample.clamp(-1, 1)
        psnr = 10 * torch.log10(4 / (rec - x).square().flatten(1).mean(1))
        distance = perceptual(rec, x).flatten()
        stats += torch.stack((errors[:, :3].mean(1).sum(), errors[:, 3:].mean(1).sum(),
                              psnr.sum(), distance.sum())).double()
    if not torch.isfinite(stats).all():
        raise RuntimeError("Non-finite validation metric")
    return stats


def validate(output, images):
    perceptual = perceptual_loss()
    validation = DataLoader(Images(VALIDATION, images), batch_size=4, num_workers=8, pin_memory=True)
    combined = []
    for epoch in range(EPOCHS + 1):
        result_path = output / f"epoch-{epoch:02d}-validation.json"
        if result_path.is_file():
            combined.append(json.loads(result_path.read_text()))
            continue
        model = load_vae(checkpoint(output, epoch), ASSETS / "eq-vae", DEVICE)
        stats = validation_totals(model, perceptual, validation)
        rotation, scale, psnr, distance = (stats / len(images)).tolist()
        result = {"epoch": epoch, "images": len(images), "rotation": rotation, "scale": scale,
                  "psnr_posterior_mean": psnr, "lpips_posterior_mean": distance}
        save_json(result_path, result)
        print(f"Validation epoch {epoch}: R={rotation:.5f} S={scale:.5f} "
              f"PSNR={psnr:.4f} LPIPS={distance:.5f}")
        combined.append(result)
    save_json(output / "validation.json", combined)


def smoke_test(output, images, microbatch):
    torch.manual_seed(SEED)
    perceptual = perceptual_loss()
    print("Smoke test: verified all five pretrained LPIPS projection weights")
    with TemporaryDirectory(prefix="smoke-", dir=output) as scratch:
        scratch = Path(scratch)
        _, model, disc, ae_opt, disc_opt = setup_train(scratch)
        before = model.decoder.conv_out.weight.detach().clone()
        dataset = Images(TRAIN, random.Random(SEED).sample(images, 60), epoch=1)
        batches = DataLoader(dataset, batch_size=BATCH, num_workers=8, pin_memory=True)
        transforms = [(1.0, 0), (0.75, 1)] * 3
        for index, (batch, transform) in enumerate(zip(batches, transforms, strict=True)):
            if index == 2:
                start = perf_counter()
            losses = train_step(model, disc, perceptual, ae_opt, disc_opt, batch, microbatch, transform)
            if not torch.isfinite(losses).all():
                raise RuntimeError(f"Smoke training produced non-finite loss for {transform}")
        seconds = perf_counter() - start
        if torch.equal(before, model.decoder.conv_out.weight):
            raise RuntimeError("Smoke training did not update the VAE decoder")
        updated = model.decoder.conv_out.weight.detach().cpu()
        save_vae(model, scratch, 1)
        del model, disc, ae_opt, disc_opt
        reloaded = load_vae(checkpoint(scratch, 1), ASSETS / "eq-vae", DEVICE)
        if not torch.equal(updated, reloaded.decoder.conv_out.weight.detach().cpu()):
            raise RuntimeError("Smoke checkpoint changed during save and reload")
        samples = load_manifest(VALIDATION, 2, SEED + 1, output / "validation_manifest.json")
        held_out = Images(VALIDATION, random.Random(SEED + 1).sample(samples, 40))
        batches = DataLoader(held_out, batch_size=4, num_workers=4, pin_memory=True)
        validation_start = perf_counter()
        metrics = validation_totals(reloaded, perceptual, batches) / len(held_out)
        validation_seconds = perf_counter() - validation_start
        rotation, scale, psnr, distance = metrics.tolist()
        print(f"Smoke test: training {40 / seconds:.1f} img/s, "
              f"validation {len(held_out) / validation_seconds:.1f} img/s, "
              f"peak reserved={torch.cuda.max_memory_reserved()/2**30:.2f} GiB")
        print(f"Smoke test: held-out R={rotation:.5f} S={scale:.5f} "
              f"PSNR={psnr:.4f} LPIPS={distance:.5f}")
    print("Smoke test passed: training, checkpoint reload, and held-out validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--microbatch", type=int, default=2)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--validate", action="store_true")
    stage.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.microbatch not in (1, 2, 5, 10):
        parser.error("--microbatch must divide the effective batch of 10")
    if torch.cuda.device_count() != 1:
        parser.error("expose only the physical GPU 1 with CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)
    images = load_manifest(TRAIN, 6, SEED, args.output / "train_manifest.json")
    print(f"Fixed ImageNet subset: {len(images):,} training images, seed {SEED}")
    if args.smoke:
        smoke_test(args.output, images, args.microbatch)
    elif args.validate:
        if not (args.output / "training_complete.json").is_file():
            parser.error("training checkpoints for epochs 0–5 are required for validation")
        images = load_manifest(VALIDATION, 2, SEED + 1, args.output / "validation_manifest.json")
        validate(args.output, images)
    else:
        train(args.output, images, args.microbatch)


if __name__ == "__main__":
    main()
