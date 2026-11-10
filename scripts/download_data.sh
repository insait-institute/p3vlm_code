#!/bin/bash
# Download weights and data for p3vlm into the default locations used by configs/tune3d/*.yaml.
#
#   bash scripts/download_data.sh            # everything except the released checkpoint
#   bash scripts/download_data.sh weights    # Qwen3-VL-4B-Instruct + SceneSplat backbone -> weights/
#   bash scripts/download_data.sh anno       # GSPlan_anno annotations              -> $GSPLAN_ANNO_ROOT
#   bash scripts/download_data.sh scannet    # ScanNet 3DGS scenes (gated, ~14 GB)  -> $SCANNET_GS_ROOT
#   bash scripts/download_data.sh ckpt       # released tune3d checkpoints          -> weights/p3vlm/
#
# The ScanNet scenes are gated: accept the terms on
#   https://huggingface.co/datasets/GaussianWorld/scannet_default_fixed_xyz_3dgs_preprocessed_wo_feat
# and authenticate (`huggingface-cli login` or `export HF_TOKEN=...`) first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

WEIGHTS_REPO="${WEIGHTS_REPO:-amhalacheva/p3vlm}"          # SceneSplat backbone + tune3d checkpoints
ANNO_REPO="${ANNO_REPO:-amhalacheva/GSPlan_anno}"
SCANNET_GS_ROOT="${SCANNET_GS_ROOT:-data_root/scannet_gs}"
GSPLAN_ANNO_ROOT="${GSPLAN_ANNO_ROOT:-data_root/GSPlan_anno}"
HF="huggingface-cli download"

what="${1:-all}"
want() { [ "$what" = all ] && [ "$1" != ckpt ] || [ "$what" = "$1" ]; }

if want weights; then
  echo ">>> Qwen3-VL-4B-Instruct -> weights/Qwen3-VL-4B-Instruct"
  $HF Qwen/Qwen3-VL-4B-Instruct --local-dir weights/Qwen3-VL-4B-Instruct
  echo ">>> SceneSplat PT-v3 backbone -> weights/scenesplat/model.pth"
  $HF "$WEIGHTS_REPO" scenesplat/model.pth --local-dir weights
fi
if want anno; then
  echo ">>> annotations $ANNO_REPO -> $GSPLAN_ANNO_ROOT"
  $HF "$ANNO_REPO" --repo-type dataset --local-dir "$GSPLAN_ANNO_ROOT"
fi
if want scannet; then
  echo ">>> ScanNet 3DGS scenes -> $SCANNET_GS_ROOT"
  python scripts/download_scannet_gs.py --root "$SCANNET_GS_ROOT" --splits train,val
fi
if want ckpt; then
  echo ">>> released checkpoints -> weights/p3vlm/{tune3d_stage1_align,tune3d_stage2_posttrain}/pytorch_model.bin"
  $HF "$WEIGHTS_REPO" tune3d_stage1_align/pytorch_model.bin tune3d_stage2_posttrain/pytorch_model.bin \
      --local-dir weights/p3vlm
fi
echo "done."
