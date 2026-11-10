#!/bin/bash
#SBATCH --job-name=p3vlm_tune3d
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=140G
#SBATCH --time=72:00:00
#SBATCH --output=%x_%j.out
# =============================================================================
# Train p3vlm in the tune3d setting: stage 1 (alignment, 5 epochs) -> stage 2
# (post-training, 15 epochs, initialised from stage 1's best.pth).
#
#   bash scripts/train.sh                 # both stages, 1 GPU (works under sbatch too)
#   STAGE=1 bash scripts/train.sh         # stage 1 only
#   STAGE=2 STAGE1_CKPT=<dir>/best.pth bash scripts/train.sh
#   GPUS=2 bash scripts/train.sh          # multi-GPU; grad-accum is derived to keep batch 64
#
# Reference run: 1x H200 (141 GB), batch 8 x grad-accum 8 = effective batch 64, bf16.
# Outputs: training_results/p3vlm_tune3d_stage{1_align,2_posttrain}[_TAG]/
#   best.pth/pytorch_model.bin, config.json, eval_results/, checkpoints/ (resume state)
#
# Env knobs: GPUS (1) BATCHSIZE (8) GRAD_ACCUM (derived) TARGET_EFF_BATCH (64)
#            VAL_BATCHES (50 = val subset used in the paper runs; "full" = whole val set)
#            TAG (suffix for the experiment dirs) MIXED_PRECISION (bf16) EXTRA (hydra overrides)
# Data/weights: SCANNET_GS_ROOT, GSPLAN_ANNO_ROOT (see README.md). Logging: WANDB_* env vars.
# =============================================================================
set -euo pipefail
# under sbatch the script runs from a spool copy -> use the submit dir (submit from the repo root)
if [ -n "${SLURM_JOB_ID:-}" ]; then cd "$SLURM_SUBMIT_DIR"; else cd "$(dirname "${BASH_SOURCE[0]}")/.."; fi
[ -f launch.py ] || { echo "ERROR: run/submit this script from the p3vlm repo root" >&2; exit 1; }
mkdir -p training_results/logs
export PYTHONPATH="$(pwd):$(pwd)/model/scenesplat_orig:$(pwd)/evaluator${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

STAGE="${STAGE:-all}"
GPUS="${GPUS:-1}"
BATCHSIZE="${BATCHSIZE:-8}"
TARGET_EFF_BATCH="${TARGET_EFF_BATCH:-64}"
if [ -z "${GRAD_ACCUM:-}" ]; then
  per_step=$(( BATCHSIZE * GPUS ))
  [ $(( TARGET_EFF_BATCH % per_step )) -eq 0 ] || { echo "BATCHSIZE*GPUS=$per_step does not divide $TARGET_EFF_BATCH; set GRAD_ACCUM" >&2; exit 1; }
  GRAD_ACCUM=$(( TARGET_EFF_BATCH / per_step ))
fi
VAL_BATCHES="${VAL_BATCHES:-50}"; [ "$VAL_BATCHES" = full ] && VAL_BATCHES=1000000000
TAG_SFX="${TAG:+_$TAG}"
CPUS="${SLURM_CPUS_PER_TASK:-32}"; CPU_PER_PROC=$(( CPUS / GPUS > 0 ? CPUS / GPUS : 1 ))
PORT="${PORT:-$(( 20000 + (${SLURM_JOB_ID:-$$} % 20000) ))}"

nvidia-smi -L 2>/dev/null | grep -q "^GPU [0-9]" || { echo "ERROR: no GPU visible (submit with sbatch / run on a GPU node)" >&2; exit 1; }
echo "gpus=$GPUS batch=$BATCHSIZE accum=$GRAD_ACCUM -> effective batch $(( BATCHSIZE * GRAD_ACCUM * GPUS )); val batches=$VAL_BATCHES"

# per-task batch-size overrides: the trainer reads task.<name>.{train,eval}_dataloader_args
bs_overrides() {
  python - "$1" "$BATCHSIZE" <<'PY'
import sys, yaml
cfg, bs = yaml.safe_load(open(sys.argv[1])), sys.argv[2]
out = []
for name, t in (cfg.get("task") or {}).items():
    if isinstance(t, dict):
        if "train_dataloader_args" in t: out.append(f"task.{name}.train_dataloader_args.batchsize={bs}")
        if "eval_dataloader_args" in t:  out.append(f"task.{name}.eval_dataloader_args.batchsize={bs}")
print(" ".join(out))
PY
}

# run_stage <note> <config> [hydra overrides...]; launch.py does not propagate the trainer's
# exit status, so success is checked on the log and on best.pth.
run_stage() {
  local note="$1" cfg="$2"; shift 2
  local log="training_results/logs/${note}_$(date +%Y%m%d_%H%M%S).log"
  echo "=============== $note ($cfg) -> log: $log"
  set +e
  python launch.py --mode accelerate --mixed_precision "${MIXED_PRECISION:-bf16}" \
      --config "$cfg" --gpu_per_node "$GPUS" --num_nodes 1 --cpu_per_task "$CPU_PER_PROC" --port "$PORT" \
      note="$note" $(bs_overrides "$cfg") training.gradient_accumulation_steps="$GRAD_ACCUM" \
      eval.num_batch_val="$VAL_BATCHES" "$@" ${EXTRA:-} 2>&1 | tee "$log"
  set -e
  if grep -qE "Traceback \(most recent call last\)|Error executing job" "$log"; then
    echo "ERROR: $note failed, see $log" >&2; exit 1
  fi
  [ -e "training_results/p3vlm_${note}/best.pth" ] || { echo "ERROR: $note wrote no best.pth" >&2; exit 1; }
}

S1_NOTE="tune3d_stage1_align${TAG_SFX}"
S2_NOTE="tune3d_stage2_posttrain${TAG_SFX}"
if [ "$STAGE" = all ] || [ "$STAGE" = 1 ]; then
  run_stage "$S1_NOTE" configs/tune3d/stage1_align.yaml
fi
if [ "$STAGE" = all ] || [ "$STAGE" = 2 ]; then
  if ls -d "training_results/p3vlm_${S2_NOTE}/checkpoints/checkpoint_"* >/dev/null 2>&1; then
    # the trainer resumes from exp_dir/checkpoints only when pretrained_ckpt_path is empty
    echo "resuming stage 2 from training_results/p3vlm_${S2_NOTE}/checkpoints"
    run_stage "$S2_NOTE" configs/tune3d/stage2_posttrain.yaml
  else
    S1_CKPT="${STAGE1_CKPT:-$(pwd)/training_results/p3vlm_${S1_NOTE}/best.pth}"
    [ -e "$S1_CKPT" ] || { echo "ERROR: stage-1 checkpoint not found: $S1_CKPT (run STAGE=1 or set STAGE1_CKPT)" >&2; exit 1; }
    run_stage "$S2_NOTE" configs/tune3d/stage2_posttrain.yaml pretrained_ckpt_path="$S1_CKPT"
  fi
fi
echo "done. Evaluate with: CKPT=training_results/p3vlm_${S2_NOTE}/best.pth bash scripts/eval.sh"
