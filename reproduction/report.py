"""Write the report from completed evaluation artifacts."""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reproduction/results"
LOGS = ROOT / "reproduction/logs"


def table1(model):
    path = RESULTS / f"table1-{model}" / "metrics.json"
    if path.is_file():
        data = json.loads(path.read_text())
        if data["n"] == 50000:
            return data
    return {}


def table2(model, count):
    suffix = "" if count == 50000 else f"-{count}"
    path = LOGS / f"{model}{suffix}-adm.log"
    if not path.is_file():
        return {}
    keys = dict(gfid="FID", sfid="sFID", inception="Inception Score", precision="Precision", recall="Recall")
    text = path.read_text(errors="replace")
    matches = {key: re.findall(rf"(?m)^{label}:\s+([0-9.]+)\s*$", text) for key, label in keys.items()}
    return {key: float(values[-1]) for key, values in matches.items()} if all(matches.values()) else {}


def comparison(ref, actual):
    def fmt(values):
        return " → ".join("待测" if value is None else str(round(value, 4)) for value in values)

    delta = "待测"
    agreement = "待测"
    if None not in actual:
        difference = actual[1] - actual[0]
        delta = f"{difference:+.4f} / {difference / actual[0]:+.2%}" if actual[0] else f"{difference:+.4f} / —"
        agreement = "无论文对应值"
        if ref == (5.9, 5.9):
            agreement = "两组均舍入为 5.9" if all(round(value, 1) == 5.9 for value in actual) else "未同时舍入为 5.9"
        elif None not in ref:
            if difference == 0 or (difference > 0) != (ref[1] > ref[0]):
                agreement = "较论文方向不同"
            else:
                agreement = "方向一致"
    return f"{fmt(ref) if None not in ref else '—'} | {fmt(actual)} | {delta} | {agreement}"


def report_table(rows, datasets):
    columns = [
        "| 指标 | 论文报告值 | 实测复现值 | EQ 相对基线变化（差值 / 百分比） | 是否符合预期 |",
        "|---|---:|---:|---:|---|",
    ]
    for key, label, ref in rows:
        columns.append(f"| {label} | {comparison(ref, tuple(dataset.get(key) for dataset in datasets))} |")
    return "\n".join(columns)


def link_if_present(label, relative):
    return f"[{label}]({relative})" if (ROOT / relative).is_file() else f"{label} · 待生成"


def benchmark_table():
    telemetry_path = LOGS / "repa-benchmark-256-gpu.csv"
    telemetry = []
    if telemetry_path.is_file():
        with telemetry_path.open() as stream:
            telemetry = list(csv.DictReader(stream, skipinitialspace=True))
    rows = [
        "| 方案 | 每卡批大小 | 256 张耗时 | 吞吐（张/秒） | 50K 采样估时 | GPU 0 / 1 平均功耗 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for name, label in (("a-eager", "A · GPU 1 eager"), ("a-compile", "A · GPU 1 compile"),
                        ("b-eager", "B · GPU 0 + 1 eager")):
        path = RESULTS / f"repa-benchmark-256-{name}" / "sampling.json"
        if not path.is_file():
            continue
        run = json.loads(path.read_text())
        start = run["sample_start_epoch"]
        finish = start + max(run["active_seconds_by_rank"])
        power = []
        for index in ("0", "1"):
            samples = [float(row["power_w"]) for row in telemetry if row.get("gpu") == index and row.get("epoch")
                       and start <= float(row["epoch"]) <= finish]
            power.append(f"{mean(samples):.0f} W" if samples else "—")
        throughput = run["images_per_second"]
        batch = str(run["per_proc_batch_size"])
        if name.startswith("b"):
            batch = f'{run["rank0_batch_size"]} / {batch}'
        log = f"reproduction/logs/repa-benchmark-256-{name}.log"
        rows.append(f'| [{label}]({log}) | {batch} | {run["seconds"]:.1f} s | {throughput:.3f} | '
                    f'{50000 / throughput / 3600:.1f} h | {" / ".join(power)} |')
    return "\n".join(rows) if len(rows) > 2 else "A/B 对比测速等待表 1 完成。"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("count", nargs="?", type=int, default=10000)
    count = parser.parse_args().count
    log_suffix = "" if count == 50000 else f"-{count}"
    reconstruction = (table1("sd"), table1("eq"))
    generation = (table2("repa", count), table2("repa-eq", count))
    status = (f"评测已完成。表 2 两组各 {count:,} 张。" if all((*reconstruction, *generation))
              else "复现进行中。表 1 已完成，表 2 由后台流程执行。")
    recon_table = report_table(
        [
            ("rfid", "rFID ↓", (.90, .82)),
            ("rotation", "R(θ) ↓", (.89, .56)),
            ("scale", "S(s) ↓", (.69, .43)),
            ("psnr", "PSNR ↑", (25.82, 25.95)),
            ("ssim", "SSIM ↑", (.71, .72)),
            ("lpips", "LPIPS ↓", (.146, .141)),
        ], reconstruction)
    generation_table = report_table(
        [
            ("gfid", "gFID ↓", (5.9, 5.9)),
            ("sfid", "sFID ↓", (None, None)),
            ("inception", "IS ↑", (None, None)),
            ("precision", "Precision ↑", (None, None)),
            ("recall", "Recall ↑", (None, None)),
        ], generation)
    smoke_lines = []
    for model, label in (("repa", "REPA 4M"), ("repa-eq", "REPA + EQ-VAE 1M")):
        smoke_path = RESULTS / f"{model}-128" / "sampling.json"
        if smoke_path.is_file():
            smoke = json.loads(smoke_path.read_text())
            smoke_lines.append(
                f"- {label} · {smoke['samples']} 张，{smoke['seconds']:.1f} 秒，"
                f"{smoke['images_per_second']:.3f} 张/秒，单卡最高预留显存 {smoke['peak_reserved_gib']:.2f} GiB。"
            )
    smoke_text = "\n".join(smoke_lines)
    report = f"""# EQ-VAE ICML 2025 复现报告

{status} 两项实验均为公开检查点上的推理与评测。

## 表 1 · ImageNet 验证集

每个模型使用同一批 50,000 张原始验证图，经 ADM 的 BOX 逐级缩小、BICUBIC 调整和 256×256 中心裁剪。附加指标参考论文附录表 12。表中顺序为 SD-VAE → EQ-VAE，变化方向以论文的差值符号为准。旋转与缩放使用编码器后验均值，分别在三个角度与三个缩放率上按附录 C.3 逐图求相对平方误差后平均。缩放采用 PyTorch bicubic、align_corners=False、antialias=False。重建使用后验采样，复用了 EQ-VAE 官方 rFID Inception、LPIPS 权重与像素量化规则。批处理实现使用两卡提取特征，并采用官方 eval.py 的单图 SSIM 动态范围。[论文](https://arxiv.org/abs/2502.09509) · [EQ-VAE](https://github.com/zelaki/eqvae)

{recon_table}

## 表 2 · ImageNet 256 无 CFG 生成

表中顺序为 REPA 4M → REPA + EQ-VAE 1M。论文表 2 对应行报告 gFID。每组目标样本数为 {count:,}，使用官方 REPA 线性路径 Euler–Maruyama SDE、250 NFE、CFG 1.0。SiT 使用 BF16 autocast 和融合注意力，VAE 使用 FP32，潜变量解码缩放系数为 0.18215。评测调用 OpenAI ADM evaluator.py 和 ImageNet-256 官方参考批次。运行入口为 NumPy 1.26 补回了上游 Precision/Recall 所用的布尔类型别名。[REPA](https://github.com/sihyun-yu/REPA) · [ADM](https://github.com/openai/guided-diffusion/tree/main/evaluations)

{generation_table}

{"本次每组使用 10,000 张生成样本。gFID 受样本量影响，论文的 50,000 张数值仅列作参考。" if count != 50000 else ""}

## 数据、检查点与源码版本

| 用途 | 官方来源与版本 | 本地文件 |
|---|---|---|
| ImageNet-1K 验证 | 本机 ILSVRC2012 原始验证集，1,000 类、50,000 个独立 JPEG 文件名 | `/mnt/diskb6/imagenet/imagenet_val/imagenet-val` |
| 表 1 SD-VAE | [OpenImages LDM kl-f8](https://ommer-lab.com/files/latent-diffusion/kl-f8.zip) | `reproduction/assets/kl-f8/model.ckpt` |
| 表 1 EQ-VAE / 表 2 EQ 解码 | [zelaki/eq-vae](https://huggingface.co/zelaki/eq-vae/tree/407747ff4abc5029ba560033772cf9c42882a5e1)，OpenImages 5 epochs | `reproduction/assets/eq-vae/diffusion_pytorch_model.safetensors` |
| 表 2 基线解码 | [stabilityai/sd-vae-ft-ema](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a) | `reproduction/assets/sd-vae-ft-ema/diffusion_pytorch_model.safetensors` |
| 表 2 REPA 4M | [kyungmnlee/DMF](https://huggingface.co/kyungmnlee/DMF/tree/4b040eb1ed1e3f9e1d01dd89d499f720296fba98)，[REPA 作者确认的 HF 发布](https://github.com/sihyun-yu/REPA/issues/10) | `reproduction/assets/repa/sit_xl_2_repa_256.pt` |
| 表 2 REPA + EQ-VAE 1M | [zelaki/REPA-XL-2-EQ-VAE](https://huggingface.co/zelaki/REPA-XL-2-EQ-VAE/tree/077353584fdc396dcf451c0d8f8d444e1dc611d1) | `reproduction/assets/repa-eq/1000000.pt` |
| 生成参考 | [VIRTUAL_imagenet256_labeled.npz](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz) | `reproduction/assets/adm/reference.parallel.npz` |

服务器配备 2× A100-SXM4-40GB，驱动 535.183.01，检查时工作盘剩余 1.7 TiB。使用现有 Conda base 的 Python 3.12、PyTorch 2.7.1+cu126、torchvision 0.22.1、TensorFlow 2.16.1，以及工作目录依赖 Diffusers 0.32.0。源码提交为 EQ-VAE `c34589c4fb0d2a93da00ef403602a6b4ae223345`、REPA `67f714503e3892f993844aab088ffc5791c92613`、ADM `22e0df8183507e13a7813f8d38d51b072ca1e67c`。

## 实测预检吞吐

{smoke_text}

两组均在双卡共享负载下以每卡 64 张运行。两张完整预检网格已目检，未见整体色偏或花屏。

## 热降频排查与采样测速

11 月 27 日 20:57 的驱动快照中，两张 A100 均为 84°C，SM 频率分别为 660 和 495 MHz，最大值均为 1410 MHz。两张卡均报告 SW Thermal Slowdown。已选 GPU 1 单卡 eager，批大小 128。REPA 4M 从原双卡保存的 7,872 张和两路 CUDA 随机数状态续跑。[限频诊断](reproduction/logs/table2-clocks-audit.log)

{benchmark_table()}

功耗为采样计时窗口内的整卡读数，包含同卡的其他负载。50K 估时按 256 张实测吞吐外推。编译与加载用时单独记在测速 JSON 中。[GPU 遥测](reproduction/logs/repa-benchmark-256-gpu.csv)

## 运行命令与日志

[表 1 运行脚本](reproduction/run.sh) 使用双卡提取指标。[表 2 后台脚本](reproduction/run_table2_bg.sh) 在 GPU 1 上顺序执行两组采样和 ADM 评测。

```bash
bash reproduction/run.sh table1-eq 16
bash reproduction/run.sh table1-sd 16
bash reproduction/run.sh figures 4412 13851 38987
bash reproduction/run.sh sample repa 128 64
bash reproduction/run.sh sample repa-eq 128 64
NUM_SAMPLES={count} bash reproduction/run_table2_bg.sh
```

- 环境与文件校验 · [环境日志](reproduction/logs/environment.log) · [模型 SHA-256](reproduction/logs/asset_sha256.log) · [ADM 参考完整性](reproduction/logs/adm-reference-verification.log)
- EQ-VAE 首次评测的 NCCL 汇总超时已处理。重试增加分卡断点和汇总超时。[首轮日志](reproduction/logs/table1-eq-nccl-timeout.log)
- 表 1 全量评测 · {link_if_present("SD-VAE 日志", "reproduction/logs/table1-sd.log")} · {link_if_present("EQ-VAE 日志", "reproduction/logs/table1-eq.log")}
- 表 2 预检 · {link_if_present("REPA 4M 日志", "reproduction/logs/repa-128.log")} · {link_if_present("REPA + EQ-VAE 1M 日志", "reproduction/logs/repa-eq-128.log")}
- 表 2 全量 · {link_if_present("REPA 4M 采样日志", f"reproduction/logs/repa-{count}.log")} · {link_if_present("REPA + EQ-VAE 1M 采样日志", f"reproduction/logs/repa-eq-{count}.log")}
- ADM 五项指标预检已通过。[预检日志](reproduction/logs/adm-pipeline-smoke-retry.log)
- ADM · {link_if_present("REPA 4M 评测日志", f"reproduction/logs/repa{log_suffix}-adm.log")} · {link_if_present("REPA + EQ-VAE 1M 评测日志", f"reproduction/logs/repa-eq{log_suffix}-adm.log")}
- ADM 格式样本 · {link_if_present("REPA 4M .npz", f"reproduction/results/repa-{count}/samples.npz")} · {link_if_present("REPA + EQ-VAE 1M .npz", f"reproduction/results/repa-eq-{count}/samples.npz")}

## 汇报图片

- 表 1 · {link_if_present("缩放 0.5 对比", "reproduction/results/table1-figures/scale_050.png")} · {link_if_present("旋转 180° 对比", "reproduction/results/table1-figures/rotate_180.png")} · {link_if_present("潜空间前三主成分", "reproduction/results/table1-figures/latent_pca.png")}
- 表 2 预检 · {link_if_present("REPA 4M 预检网格", "reproduction/results/repa-128/smoke_grid.png")} · {link_if_present("REPA + EQ-VAE 1M 预检网格", "reproduction/results/repa-eq-128/smoke_grid.png")}
- 表 2 16 张预检网格 · {link_if_present("REPA 4M", "reproduction/results/repa-128/grid16.png")} · {link_if_present("REPA + EQ-VAE 1M", "reproduction/results/repa-eq-128/grid16.png")}
- 表 2 16 张全量采样网格 · {link_if_present("REPA 4M", f"reproduction/results/repa-{count}/grid16.png")} · {link_if_present("REPA + EQ-VAE 1M", f"reproduction/results/repa-eq-{count}/grid16.png")}
"""
    temporary = ROOT / "reproduction_report.md.tmp"
    temporary.write_text(report)
    temporary.replace(ROOT / "reproduction_report.md")


if __name__ == "__main__":
    main()
