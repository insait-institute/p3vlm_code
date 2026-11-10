# Troubleshooting

## Environment build

### flash-attn: `nvcc fatal : Unsupported gpu architecture 'compute_120'`
Building flash-attn from git HEAD (2.8.x) hardcodes `sm_120`, which needs CUDA ≥ 12.8.
With the CUDA 12.4 toolkit this always fails, GPU or not. `scripts/setup_env.sh` therefore
installs the prebuilt wheel for torch 2.4 / cu12 / cp310:

```bash
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

To build from source instead, pin the version and arch:
`FLASH_ATTN_CUDA_ARCHS=90 MAX_JOBS=4 pip install flash-attn==2.7.4.post1 --no-build-isolation`.

### Compiler errors while building pointops / pointgroup_ops
nvcc 12.4 rejects gcc ≥ 14. Point the build at an older compiler (tested: gcc 10.5):

```bash
GCC_DIR=/path/to/gcc-10.5.0 bash scripts/setup_env.sh
```

These extensions honour `TORCH_CUDA_ARCH_LIST`, so they can be built on a machine without a
GPU. Set it to the GPU you will train on (`9.0` H100/H200, `8.0` A100, `8.6` RTX A6000).

### One package fails during `pip install -r requirements.txt`
The setup script retries package by package when the bulk install fails. The `SUMMARY`
block at the end lists exactly which steps failed.

### `ModuleNotFoundError: No module named 'pointcept'`
The vendored SceneSplat code imports `pointcept` as a top-level package, so
`model/scenesplat_orig` must be on `PYTHONPATH`. `scripts/train.sh`, `scripts/eval.sh` and
`scripts/activate_env.sh` set it; set it yourself when calling `python` directly:

```bash
export PYTHONPATH=$(pwd):$(pwd)/model/scenesplat_orig:$(pwd)/evaluator:$PYTHONPATH
```

## Training

### Out of memory
The reference runs used one 141 GB H200 at batch 8 × grad-accum 8. On smaller GPUs keep the
effective batch at 64 by trading batch size for accumulation, e.g.
`BATCHSIZE=2 GRAD_ACCUM=32 bash scripts/train.sh` (48 GB GPUs). Fine-tuning the 3D encoder
keeps its activations for ~90k gaussians per scene, so it needs more memory than a
frozen-encoder run.

### wandb asks for a login / no internet on the compute node
Logging goes through wandb. Either export `WANDB_API_KEY` (and optionally `WANDB_ENTITY`), or
disable it with `WANDB_MODE=offline` (sync later) or `WANDB_MODE=disabled`.

### The sentence-similarity metric tries to download a model
The caption evaluator loads `sentence-transformers/all-MiniLM-L6-v2` into `./all-MiniLM-L6-v2`
on first use. On offline nodes, run any evaluation once on a machine with internet (or copy
that folder into the repo root).

## Reference: verified working versions

```
python 3.10        torch 2.4.0+cu124      torchvision 0.19.0+cu124
transformers 4.57  flash-attn 2.7.4.post1 spconv-cu124
pointops           pointgroup_ops         torch-geometric / scatter / sparse / cluster
CUDA toolkit 12.4  gcc/g++ 10.5.0
```
