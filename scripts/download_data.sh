#!/bin/bash
# Download weights and data for p3vlm into the default locations used by configs/tune3d/*.yaml.
#
#   bash scripts/download_data.sh            # everything except the released checkpoints
#   bash scripts/download_data.sh weights    # Qwen3-VL-4B-Instruct + SceneSplat backbone -> weights/
#   bash scripts/download_data.sh anno       # training/eval annotations                 -> $GSPLAN_ANNO_ROOT
#   bash scripts/download_data.sh scannet    # ScanNet 3DGS scenes (gated)               -> $SCANNET_GS_ROOT
#   bash scripts/download_data.sh ckpt       # released tune3d checkpoints               -> weights/p3vlm/
#
# Access: INSAIT-Institute/p3_vlm and the ScanNet scenes
# (GaussianWorld/scannet_default_fixed_xyz_3dgs_preprocessed_wo_feat) are gated. Request access on both
# Hugging Face pages, then authenticate (`huggingface-cli login` or `export HF_TOKEN=...`).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

P3_REPO="${P3_REPO:-INSAIT-Institute/p3_vlm}"     # SceneSplat backbone, tune3d checkpoints, annotations
SCANNET_GS_ROOT="${SCANNET_GS_ROOT:-data_root/scannet_gs}"
GSPLAN_ANNO_ROOT="${GSPLAN_ANNO_ROOT:-data_root/GSPlan_anno}"
HF="huggingface-cli download"

what="${1:-all}"
want() { [ "$what" = all ] && [ "$1" != ckpt ] || [ "$what" = "$1" ]; }

if want weights; then
  echo ">>> Qwen3-VL-4B-Instruct -> weights/Qwen3-VL-4B-Instruct"
  $HF Qwen/Qwen3-VL-4B-Instruct --local-dir weights/Qwen3-VL-4B-Instruct
  echo ">>> SceneSplat PT-v3 backbone -> weights/scenesplat/model.pth"
  $HF "$P3_REPO" scenesplat/model.pth --local-dir weights
fi
if want anno; then
  echo ">>> annotations ($P3_REPO training_data/) -> $GSPLAN_ANNO_ROOT"
  tmp="$(mktemp -d)"
  $HF "$P3_REPO" --include "training_data/*" --local-dir "$tmp"
  mkdir -p "$GSPLAN_ANNO_ROOT"
  cp -r "$tmp/training_data/scannet" "$GSPLAN_ANNO_ROOT/"
  rm -rf "$tmp"
fi
if want scannet; then
  echo ">>> ScanNet 3DGS scenes -> $SCANNET_GS_ROOT"
  python scripts/download_scannet_gs.py --root "$SCANNET_GS_ROOT" --splits train,val
fi
if want ckpt; then
  echo ">>> released checkpoints -> weights/p3vlm/{tune3d_stage1_align,tune3d_stage2_posttrain}/pytorch_model.bin"
  $HF "$P3_REPO" --include "tune3d_*" --local-dir weights/p3vlm
fi
echo "done."
