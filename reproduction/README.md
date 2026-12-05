# 复现实验脚本

本目录包含论文表 1、表 2 和图 5 的本地复现实验代码。部分实验采用小规模数据和短训设置，具体参数见各脚本。

| 入口 | 用途 |
| --- | --- |
| `table1.py`、`run.sh` | 重建指标、等变性误差及可视化，REPA 采样和 ADM 评测 |
| `table1_gfid.py`、`run_table1_gfid.sh` | SD-VAE 与 EQ-VAE 的 DiT 训练和 gFID 对比 |
| `table1_rows3_10.py`、`run_table1_rows3_10.sh` | SDXL、SD3、SD-VAE-16 和 VQ-GAN 的短训对比 |
| `table2.py`、`table2_single.py`、`run_table2_bg.sh` | 公开 REPA 检查点的采样和评测 |
| `table2_short.py`、`run_table2_short.sh` | 表 2 的短训对比 |
| `figure5_*.py`、`run_figure5_*.sh` | 图 5 的数据准备、微调和生成评测 |
| `adm_compat.py` | ADM 评测入口的 NumPy 兼容处理 |
| `report.py` | 从本地实验结果生成报告 |

## 环境和路径

先按根目录 README 安装环境。复现脚本还使用 NumPy、SciPy、Pillow、Matplotlib、scikit-image、safetensors 和 TensorFlow。此前本机运行使用 Python 3.12、PyTorch 2.7.1、torchvision 0.22.1、Diffusers 0.32.0、NumPy 1.26 和 TensorFlow 2.16.1。

运行前按实际机器修改脚本中的 Python 路径、ImageNet 路径及 GPU 设置。现有启动脚本中的 Python 路径为 `/home/WVK/anaconda3/bin/python`，ImageNet 默认位于 `/mnt/diskb6/imagenet`。`run_table1_rows3_10.sh` 和 `run_table2_short.sh` 分别支持通过 `TABLE1_PYTHON`、`TABLE2_PYTHON` 指定解释器。

## 第三方源码

在仓库根目录执行以下命令准备所用源码。

```bash
mkdir -p reproduction/sources
git clone https://github.com/sihyun-yu/REPA.git reproduction/sources/REPA
git -C reproduction/sources/REPA checkout 67f714503e3892f993844aab088ffc5791c92613
git clone https://github.com/openai/guided-diffusion.git reproduction/sources/guided-diffusion
git -C reproduction/sources/guided-diffusion checkout 22e0df8183507e13a7813f8d38d51b072ca1e67c
git clone --branch v1.0 https://github.com/valeoai/MaskGIT-pytorch.git reproduction/sources/maskgit-v1
```

按各上游项目的说明安装所需依赖。

## 数据与权重

ImageNet 训练集和验证集需要自行准备。根据所运行的实验，将权重放到下表对应位置。

| 本地位置 | 来源或内容 |
| --- | --- |
| `assets/kl-f8/model.ckpt` | [LDM kl-f8](https://ommer-lab.com/files/latent-diffusion/kl-f8.zip) |
| `assets/eq-vae/` | [zelaki/eq-vae](https://huggingface.co/zelaki/eq-vae) 的 Diffusers 权重和配置 |
| `assets/sd-vae-ft-ema/` | [stabilityai/sd-vae-ft-ema](https://huggingface.co/stabilityai/sd-vae-ft-ema) |
| `assets/repa/sit_xl_2_repa_256.pt` | [kyungmnlee/DMF](https://huggingface.co/kyungmnlee/DMF) 的 REPA 4M 检查点 |
| `assets/repa-eq/1000000.pt` | [zelaki/REPA-XL-2-EQ-VAE](https://huggingface.co/zelaki/REPA-XL-2-EQ-VAE) |
| `assets/adm/reference.parallel.npz` | [ADM ImageNet-256 参考批次](https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz) |
| `assets/adm/classify_image_graph_def.pb` | ADM evaluator 所用的 Inception 图 |
| `assets/metrics/` | LPIPS 与 rFID 的评测权重，具体文件见预检函数 |
| `assets/table1-rows3-10/<family>/base/` | SDXL、SD3、SD-VAE-16、VQ-GAN 权重及对应配置，具体格式见 `table1_rows3_10.py` |

表 2 短训脚本会合并已有的两组 REPA 结果，需要先完成每组 10,000 张的采样和 ADM 评测，生成对应的日志和 `sampling.json`。

运行时生成的数据、权重、第三方源码、日志和输出目录均由根目录 `.gitignore` 排除。
