# TMMA 与 VMC：扩散模型的训练后量化

[环境安装](#环境安装) · [模型与数据](#模型与数据) · [量化重建](#量化重建) · [加载权重采样](#加载权重采样) · [校准数据生成](#校准数据生成)

本项目基于 [Q-Diffusion](https://github.com/Xiuyu-Li/q-diffusion)，在块重建前按去噪顺序将采样步划分为两组，分别选择校准样本、初始化激活量化范围并重建量化模型。

- **TMMA（按时间步分组的平均最大激活幅值截断）** 对组内各样本的最大绝对激活值取平均，用于初始化各层的量化范围，减小个别极端响应的影响。
- **VMC（方差最大化校准）** 根据候选样本带来的激活方差增益，选择用于校准的样本与时间步组合。

| 数据集 | 模型 | 量化配置 | 采样步数 | 示例生成数量 |
|---|---|---|---:|---:|
| CIFAR-10 | DDIM | W4A8 | 100 | 50,000 |
| LSUN Church | LDM-8 | W8A8 | 400 | 2,000 |

W4A8 表示 4 位权重和 8 位激活。已有量化权重可直接跳到[加载权重采样](#加载权重采样)。从全精度模型开始时，请先准备校准文件，再执行重建。

## 环境安装

```bash
git clone https://github.com/ccyace/TMMA-and-VMC.git
cd TMMA-and-VMC
conda env create -f environment.yml
conda activate qdiff
```

以下命令在仓库根目录运行，使用 Bash 续行符 `\`。在 PowerShell 中可将每条命令合并为一行，去掉行尾的 `\`。建议使用支持 CUDA 的 NVIDIA GPU。

## 模型与数据

| 模型 | 全精度权重 | 校准文件 |
|---|---|---|
| CIFAR-10 DDIM | 使用 `--use_pretrained` 加载预训练模型，下载地址见 [ckpt_util.py](ddim/functions/ckpt_util.py) | 可按[校准数据生成](#校准数据生成)中的示例准备 |
| LSUN Church LDM-8 | [百度网盘下载](https://pan.baidu.com/s/1jLthCHD01XNBgsxLACGbjg?pwd=nnm7)，提取码 `nnm7` | 另行准备 Church 的两组校准数据和逐层激活统计文件 |

以下为命令使用的相对路径。请将已有文件放到对应位置，或将命令中的路径改为实际路径。

```text
TMMA-and-VMC/
├── models/ldm/lsun_churches256/
│   ├── config.yaml
│   └── model.ckpt
├── get_calibrations/out/dynamic_cali/
│   ├── cifar_g0_slice.pt
│   ├── cifar_g1_slice.pt
│   ├── lsun_church_ldm_ddim400_sample256_g0_slice.pt
│   └── lsun_church_ldm_ddim400_sample256_g1_slice.pt
├── activation_max_avg_stats.json
└── church_ldm_layerwise_activation_statistics.json
```

`group0` 对应去噪前半程，`group1` 对应后半程。`--max_avg_json` 指定 TMMA 使用的逐层分组激活统计文件。两组校准数据和统计文件应与目标模型、采样步数及时间步调度相匹配。

## 量化重建

### CIFAR-10 · DDIM · W4A8

每组使用 4,000 个样本与时间步组合，权重和激活重建迭代次数分别为 20,000 和 5,000。此脚本在重建过程中也会执行采样。

```bash
python scripts/two_stage_quantized_sampling.py \
  --config configs/cifar10.yml --use_pretrained \
  --timesteps 100 --eta 0 --skip_type quad \
  --ptq --two_stage --quant_mode qdiff \
  --weight_bit 4 --act_bit 8 --quant_act --a_sym --split \
  --cali_st 1 --cali_batch_size 32 --cali_n 4000 \
  --cali_iters 20000 --cali_iters_a 5000 \
  --cali_data_path_group0 get_calibrations/out/dynamic_cali/cifar_g0_slice.pt \
  --cali_data_path_group1 get_calibrations/out/dynamic_cali/cifar_g1_slice.pt \
  --max_avg_json activation_max_avg_stats.json \
  -l outputs/cifar10_w4a8
```

### LSUN Church · LDM-8 · W8A8

`--recon_only` 仅执行两阶段重建并保存权重，跳过后续图像生成和解码。

```bash
python scripts/sample_diffusion_ldm.py \
  -r models/ldm/lsun_churches256/model.ckpt \
  -l outputs/church_w8a8 --seed 40 \
  --ptq --two_stage --recon_only --quant_mode qdiff \
  --weight_bit 8 --act_bit 8 --quant_act --a_sym \
  --cali_st 20 --cali_n 256 --cali_batch_size 1 \
  --cali_iters 2000 --cali_iters_a 500 \
  --cali_data_path_group0 get_calibrations/out/dynamic_cali/lsun_church_ldm_ddim400_sample256_g0_slice.pt \
  --cali_data_path_group1 get_calibrations/out/dynamic_cali/lsun_church_ldm_ddim400_sample256_g1_slice.pt \
  --max_avg_json church_ldm_layerwise_activation_statistics.json
```

重建完成后，在 `-l` 指定的目录下查找本次运行的输出子目录。

| 输出文件 | 内容 |
|---|---|
| `ckpt_stage1_group0.pth` | 去噪前半程的量化权重 |
| `ckpt_stage2_group1.pth` | 去噪后半程的量化权重 |
| `ckpt_two_stage.pth` | 包含两组权重和元数据的合并文件 |

## 加载权重采样

如果 `scripts/` 中缺少下面两个独立采样脚本，可从[包含这两个文件的提交](https://github.com/ccyace/TMMA-and-VMC/tree/5c9384ccda06820d3fcd75501d3bd20cdabdede1/scripts)取回。仅在两个文件均缺失时执行以下命令，已有脚本可跳过此步。

```bash
git restore --source=5c9384ccda06820d3fcd75501d3bd20cdabdede1 --worktree -- \
  scripts/split_sampling_from_ckpt.py scripts/split_sampling_ldm_from_ckpt.py
```

以下示例适用于单份量化模型权重。请将 `--cali_ckpt` 改为实际文件路径，并保持位宽和重建设置一致。若使用上一步生成的两组权重，请按本节末尾的说明分两次运行。

### CIFAR-10 · DDIM · 50,000 张

```bash
python scripts/split_sampling_from_ckpt.py \
  --config configs/cifar10.yml \
  --cali_ckpt checkpoints/cifar10_w4a8.pth \
  --weight_bit 4 --act_bit 8 --quant_act --a_sym --split \
  --ddim_steps 100 --skip_type quad --eta 0 \
  --max_images 50000 --seed 1234
```

### LSUN Church · LDM-8 · 2,000 张

```bash
python scripts/split_sampling_ldm_from_ckpt.py \
  -r models/ldm/lsun_churches256/model.ckpt \
  --cali_ckpt church_LDM_sample/add_w8a8_9.81/w8a8_LDM_church.pth \
  --outdir outputs/church_w8a8/samples_2k \
  --weight_bit 8 --act_bit 8 --quant_act --a_sym \
  --ddim_steps 400 --skip_type quad --eta 0 \
  --max_images 2000 --batch_size 2
```

### 使用两组重建权重

独立采样脚本每次加载一组模型参数。请保留上面对应数据集的其他参数，按下表**替换** `--cali_ckpt` 并追加相应选项。两次运行使用同一中间状态文件，切换实验时更换文件名。

| 运行顺序 | `--cali_ckpt` 指向的文件 | 追加选项 |
|---|---|---|
| 1. 保存前半程状态 | `ckpt_stage1_group0.pth` | `--first_half_only --intermediate_path ./intermediate.pt` |
| 2. 读取状态并完成采样 | `ckpt_stage2_group1.pth` | `--second_half_only --intermediate_path ./intermediate.pt` |

不要将合并文件 `ckpt_two_stage.pth` 直接传给这两个独立脚本。

## 校准数据生成

以下示例适用于 CIFAR-10。已有两组校准数据和激活统计文件时可跳过。

### 1. 使用 VMC 构建分组校准集

```bash
python -m get_calibrations.dynamic_sample_admission \
  --config configs/cifar10.yml --timesteps 100 --skip_type quad --eta 0 \
  --pool_images 1024 --budget 4000 --seed 1234 \
  --output_g0 get_calibrations/out/dynamic_cali/cifar_g0_slice.pt \
  --output_g1 get_calibrations/out/dynamic_cali/cifar_g1_slice.pt
```

`--pool_images` 控制候选轨迹数，`--budget` 控制每组目标样本对数。若候选耗尽后仍未达到目标，可增大 `--pool_images`。重建前请检查两组实际保存的样本数是否满足 `--cali_n`。

### 2. 生成 TMMA 激活统计文件

```bash
python -m qdiff.collect_layerwise_activation_statistics \
  --config configs/cifar10.yml --num_images 100 \
  --num_timesteps 100 --skip_type quad --split \
  --output_json activation_max_avg_stats.json
```

该脚本独立生成轨迹并统计激活，不会自动读取上一步选出的两个 `.pt` 文件。若要严格复用同一批校准样本，请使用基于该批样本计算的统计文件。

## 致谢

本项目基于 [Q-Diffusion](https://github.com/Xiuyu-Li/q-diffusion) 开发，感谢 [DDIM](https://github.com/ermongroup/ddim) 和 [Latent Diffusion](https://github.com/CompVis/latent-diffusion) 提供的开源实现。

许可证见 [LICENSE](LICENSE)。
