# p3vlm

A 3D vision-language model over **3D Gaussian Splatting** scenes. A SceneSplat
Point Transformer V3 backbone encodes every gaussian of a ScanNet scene; a 3D–language bridge turns
those features into scene tokens for **Qwen3-VL-4B-Instruct**, which answers questions, captions the
scene, and describes or classifies the object at a 3D point.

This repository contains the **tune3d** configuration: the SceneSplat **encoder is fine-tuned**
together with the bridge and LoRA adapters (the PT-v3 decoder is not used and is dropped).

![architecture](assets/architecture.png)

| Component | Setting |
|---|---|
| 3D backbone | SceneSplat PT-v3 (language-pretrained), `enc3` features, encoder fine-tuned, decoder dropped |
| Scene input | ≤ 90k gaussians per scene, 11 channels: color (3), opacity (1), quaternion (4), scale (3) |
| Bridge | 256-d scene features → spatial-attention projector → 8 global context tokens + ≤ 192 prompt-refined scene tokens (+ 1 location token for point prompts) |
| LLM | Qwen3-VL-4B-Instruct, LoRA r=32 / α=64 on q,k,v,o,gate,up,down |
| Point prompts | 3D point on the object surface, given in a [0, 1000] normalised scene frame |

## Contents
1. [Repository layout](#repository-layout)
2. [Setup](#setup)
3. [Data and weights](#data-and-weights)
4. [Training](#training)
5. [Evaluation](#evaluation)
6. [Inference](#inference)
7. [Configuration](#configuration)
8. [Acknowledgements and license](#acknowledgements-and-license)

## Repository layout

```
configs/tune3d/stage1_align.yaml      stage 1: alignment, 5 epochs
configs/tune3d/stage2_posttrain.yaml  stage 2: multi-task post-training, 15 epochs
configs/scenesplat_inference.py       SceneSplat PT-v3 architecture config
scripts/setup_env.sh                  build the environment
scripts/download_data.sh              download weights, annotations and ScanNet 3DGS scenes
scripts/train.sh                      train stage 1 -> stage 2 (bash or sbatch)
scripts/eval.sh                       evaluate a checkpoint on all benchmarks
inference.py                          ask a question about one scene
run.py, launch.py                     Hydra entry point and accelerate launcher
model/  data/  trainer/  evaluator/   model, datasets, trainer, metrics
model/scenesplat_orig/                vendored SceneSplat / Pointcept code (+ CUDA ops in libs/)
data_prep/                            object-classification annotations used by training
docs/TROUBLESHOOTING.md               known build and runtime issues
```

## Setup

Requirements: Linux, an NVIDIA GPU, a **CUDA 12.4** toolkit, **gcc/g++ ≤ 13** (nvcc 12.4 rejects
newer compilers; tested with 10.5), and `micromamba` or `conda`. The reference runs used one
NVIDIA H200 (141 GB).

```bash
git clone https://github.com/amhalacheva/p3vlm.git && cd p3vlm

# creates the `p3vlm` env: environment.yml + requirements.txt + flash-attn + pointops/pointgroup_ops
CUDA_HOME=/path/to/cuda-12.4 TORCH_CUDA_ARCH_LIST=9.0 bash scripts/setup_env.sh
#   TORCH_CUDA_ARCH_LIST: 9.0 = H100/H200, 8.0 = A100, 8.6 = RTX A6000. Use GCC_DIR=... for another gcc.

# check it (run on a GPU node for the on-device tests)
micromamba run -n p3vlm python scripts/verify_env.py

# activate for interactive use (also sets PYTHONPATH)
source scripts/activate_env.sh
```

Key versions: python 3.10, torch 2.4.0+cu124, transformers 4.57, flash-attn 2.7.4.post1,
spconv-cu124. Build problems are covered in [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

## Data and weights

Everything is downloaded with one script into the default locations the configs expect:

```bash
huggingface-cli login                 # the ScanNet scenes are gated, see below
bash scripts/download_data.sh         # weights + annotations + ScanNet scenes
```

| What | Source | Default location |
|---|---|---|
| Qwen3-VL-4B-Instruct | [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `weights/Qwen3-VL-4B-Instruct/` |
| SceneSplat PT-v3 backbone | [`amhalacheva/p3vlm`](https://huggingface.co/amhalacheva/p3vlm) `scenesplat/model.pth` | `weights/scenesplat/model.pth` |
| Annotations (ScanRefer, Nr3D, ScanQA, SQA3D, 3D-LLM) | [`amhalacheva/GSPlan_anno`](https://huggingface.co/datasets/amhalacheva/GSPlan_anno) | `data_root/GSPlan_anno/` (`$GSPLAN_ANNO_ROOT`) |
| ScanNet 3DGS scenes (train + val) | [`GaussianWorld/scannet_default_fixed_xyz_3dgs_preprocessed_wo_feat`](https://huggingface.co/datasets/GaussianWorld/scannet_default_fixed_xyz_3dgs_preprocessed_wo_feat) (gated: accept the terms on the dataset page first) | `data_root/scannet_gs/` (`$SCANNET_GS_ROOT`) |
| Object-classification annotations | this repository | `data_prep/` |
| Trained tune3d checkpoints (optional) | [`amhalacheva/p3vlm`](https://huggingface.co/amhalacheva/p3vlm) | `weights/p3vlm/` (`bash scripts/download_data.sh ckpt`) |

Single parts can be fetched with `bash scripts/download_data.sh {weights|anno|scannet|ckpt}`.
To keep the data elsewhere, set the two environment variables before downloading and training:

```bash
export SCANNET_GS_ROOT=/data/scannet_gs        # <root>/{train,val}/<scene_id>/{coord,color,quat,scale,opacity,instance}.npy
export GSPLAN_ANNO_ROOT=/data/GSPlan_anno      # <root>/scannet/{Scan2Cap,LL3DA_annotations,ScanQA_Leo,SQa3D_Leo}/...
```

`instance.npy` is required: training places the 3D point prompt on a gaussian that belongs to
the target object (`data.prompt_point: surface`).

## Training

Training has two stages; `scripts/train.sh` runs both and initialises stage 2 from stage 1's best
checkpoint. Run it from the repository root, directly on a GPU node or through Slurm:

```bash
bash scripts/train.sh                     # stage 1 then stage 2 on one GPU
sbatch scripts/train.sh                   # same, as a Slurm job (edit the #SBATCH header)
STAGE=1 bash scripts/train.sh             # one stage only
STAGE=2 STAGE1_CKPT=training_results/p3vlm_tune3d_stage1_align/best.pth bash scripts/train.sh
GPUS=2 bash scripts/train.sh              # multi-GPU; gradient accumulation is reduced to keep batch 64
```

| Stage | Epochs | Training tasks (mixed) | Validated on | LR (bridge / LoRA / 3D encoder) |
|---|---|---|---|---|
| 1 `stage1_align` | 5 | Scan2Cap, Nr3D (+ point-prompt variants), object classification | Scan2Cap, Nr3D, classification | 5e-4 / 1.5e-4 / 2e-5 |
| 2 `stage2_posttrain` | 15 | stage 1 tasks + ScanQA, SQA3D, 3D-LLM scene caption / dialog / planning | ScanQA, SQA3D, classification, scene caption, Scan2Cap, Nr3D | 1e-4 / 3e-5 / 4e-6 |

Both stages use AdamW (weight decay 0.05), 500 warm-up steps with cosine decay, gradient clipping
at 5, bf16, and an effective batch of 64 (batch 8 × gradient accumulation 8 on one GPU).

Outputs go to `training_results/p3vlm_tune3d_stage{1_align,2_posttrain}/`: `best.pth/` (the
checkpoint selected on validation), `config.json` (resolved config), `eval_results/` and
`checkpoints/` (full training state: re-running `scripts/train.sh` with the same `TAG` resumes an
interrupted stage from it).

Useful knobs (environment variables): `BATCHSIZE`, `GRAD_ACCUM`, `TARGET_EFF_BATCH` (64),
`VAL_BATCHES` (validation uses the first 50 batches of each val set; `full` for the whole set),
`TAG` (suffix for the experiment folders, use it to run several trainings side by side) and
`EXTRA` (additional Hydra overrides, e.g. `EXTRA="training.epochs=10"`).
On GPUs with less memory, lower `BATCHSIZE`; the gradient accumulation is derived so the effective
batch stays 64.

Logging uses Weights & Biases: set `WANDB_API_KEY` (and optionally `WANDB_ENTITY`), or run with
`WANDB_MODE=offline` / `WANDB_MODE=disabled`.

## Evaluation

```bash
CKPT=training_results/p3vlm_tune3d_stage2_posttrain/best.pth bash scripts/eval.sh
CKPT=weights/p3vlm/tune3d_stage2_posttrain bash scripts/eval.sh      # released checkpoint
MODE=val CKPT=... bash scripts/eval.sh                               # quick: val splits, first 50 batches
```

`CKPT` is a folder containing `pytorch_model.bin`. The script runs every stage-2 benchmark and
writes per-sample predictions to `training_results/p3vlm_tune3d_eval_test/eval_results/<task>/`;
the metrics are printed in the log (`training_results/logs/`).

| Task | Benchmark | Reported metrics |
|---|---|---|
| `gs_scanqa` | ScanQA | exact match (+ refined), CIDEr, BLEU, METEOR, ROUGE |
| `gs_sqa3d` | SQA3D | exact match (+ refined), CIDEr, BLEU, METEOR, ROUGE |
| `gs_classification` | ScanNet object classification at a 3D point | accuracy |
| `gs_scan2caploc`, `gs_nr3dloc` | ScanRefer (Scan2Cap) / Nr3D object captioning at a 3D point | CIDEr, BLEU, METEOR, ROUGE, sentence similarity, object-class accuracy |
| `gs_scene_cap_3dllm` | 3D-LLM scene captioning | sentence similarity, CIDEr, BLEU, METEOR, ROUGE |
| `gs_dialog_3dllm`, `gs_plan_3dllm` | 3D-LLM embodied dialogue / planning | CIDEr, BLEU, METEOR, ROUGE, sentence similarity |

The sentence-similarity metric downloads `sentence-transformers/all-MiniLM-L6-v2` into
`./all-MiniLM-L6-v2` on first use.

## Inference

`inference.py` loads one scene with the same code as the training data pipeline, builds the prompt
with the training templates, and prints the model's answer. Points are world coordinates in metres.

```bash
source scripts/activate_env.sh
CKPT=training_results/p3vlm_tune3d_stage2_posttrain/best.pth

python inference.py --ckpt $CKPT --scene scene0011_00 --task qa --question "What color is the chair in the kitchen?"
python inference.py --ckpt $CKPT --scene scene0011_00 --task describe --point 1.2 3.4 0.8   # "<class>, <caption>"
python inference.py --ckpt $CKPT --scene scene0011_00 --task classify --point 1.2 3.4 0.8
python inference.py --ckpt $CKPT --scene scene0011_00 --task scene_caption
python inference.py --ckpt $CKPT --scene scene0011_00 --task custom --prompt "How many chairs are in the room?"
```

Use `--config` if the checkpoint was trained with a different config and `--scannet-root` to read
scenes from another location.

## Configuration

`configs/tune3d/*.yaml` are complete, self-contained Hydra configs (they were generated from the
resolved configs of the reference runs, so every hyperparameter is explicit). Any key can be
overridden on the command line through the scripts' `EXTRA` variable or directly:

```bash
python launch.py --mode accelerate --mixed_precision bf16 --gpu_per_node 1 \
    --config configs/tune3d/stage1_align.yaml  note=my_run  training.epochs=3
```

The main tune3d switches live under `vision3d.backbone`: `tune_encoder: true` (fine-tune the PT-v3
encoder; its learning rate is the `encoder3d` entry of `training.optim.param_groups`) and
`drop_decoder: true` (the decoder's output is never used). Data and weight locations are the
`paths:` block, `vision3d.backbone.path` and `llm.cfg_path`.

## Acknowledgements and license

The training framework is derived from [LEO (embodied-generalist)](https://github.com/embodied-generalist/embodied-generalist);
the 3D backbone code is from SceneSplat ([GaussianWorld](https://huggingface.co/GaussianWorld)) /
[Pointcept](https://github.com/Pointcept/Pointcept); the language model is
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL); caption metrics follow Scan2Cap. ScanNet 3DGS scenes
are provided by GaussianWorld and are subject to the ScanNet terms of use.

Code is released under the MIT license ([LICENSE](LICENSE)); the vendored SceneSplat / Pointcept
code keeps its own license ([model/scenesplat_orig/LICENSE](model/scenesplat_orig/LICENSE)).
