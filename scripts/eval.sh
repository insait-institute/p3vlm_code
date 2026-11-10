#!/bin/bash
#SBATCH --job-name=p3vlm_eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=140G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.out
# =============================================================================
# Evaluate a tune3d checkpoint on the test splits of all stage-2 tasks
# (ScanQA, SQA3D, classification, 3D-LLM scene captioning, Scan2Cap, Nr3D, 3D-LLM dialog/plan).
#
#   CKPT=training_results/p3vlm_tune3d_stage2_posttrain/best.pth bash scripts/eval.sh
#   CKPT=weights/p3vlm/tune3d_stage2_posttrain bash scripts/eval.sh     # released checkpoint
#   MODE=val CKPT=... bash scripts/eval.sh     # val splits, first VAL_BATCHES batches (quick)
#
# CKPT is a directory containing pytorch_model.bin. Results are written to
# training_results/p3vlm_<NOTE>/eval_results/<task>/ and printed to the log.
# =============================================================================
set -euo pipefail
# under sbatch the script runs from a spool copy -> use the submit dir (submit from the repo root)
if [ -n "${SLURM_JOB_ID:-}" ]; then cd "$SLURM_SUBMIT_DIR"; else cd "$(dirname "${BASH_SOURCE[0]}")/.."; fi
[ -f launch.py ] || { echo "ERROR: run/submit this script from the p3vlm repo root" >&2; exit 1; }
mkdir -p training_results/logs
export PYTHONPATH="$(pwd):$(pwd)/model/scenesplat_orig:$(pwd)/evaluator${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
: "${CKPT:?set CKPT=<dir containing pytorch_model.bin>}"
[ -e "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT" >&2; exit 1; }
CKPT="$(cd "$CKPT" && pwd)"
MODE="${MODE:-test}"
NOTE="${NOTE:-tune3d_eval_${MODE}}"
BATCHSIZE="${BATCHSIZE:-8}"
VAL_BATCHES="${VAL_BATCHES:-50}"
CFG="${CFG:-configs/tune3d/stage2_posttrain.yaml}"
nvidia-smi -L 2>/dev/null | grep -q "^GPU [0-9]" || { echo "ERROR: no GPU visible" >&2; exit 1; }

BS=$(python - "$CFG" "$BATCHSIZE" <<'PY'
import sys, yaml
cfg, bs = yaml.safe_load(open(sys.argv[1])), sys.argv[2]
print(" ".join(f"task.{n}.eval_dataloader_args.batchsize={bs}"
               for n, t in (cfg.get("task") or {}).items() if isinstance(t, dict) and "eval_dataloader_args" in t))
PY
)
log="training_results/logs/${NOTE}_$(date +%Y%m%d_%H%M%S).log"
python launch.py --mode accelerate --mixed_precision "${MIXED_PRECISION:-bf16}" \
    --config "$CFG" --gpu_per_node 1 --num_nodes 1 --port "${PORT:-$(( 20000 + $$ % 20000 ))}" \
    mode="$MODE" note="$NOTE" pretrained_ckpt_path="$CKPT" eval.num_batch_val="$VAL_BATCHES" $BS ${EXTRA:-} 2>&1 | tee "$log"
grep -qE "Traceback \(most recent call last\)|Error executing job" "$log" && { echo "ERROR: evaluation failed, see $log" >&2; exit 1; }
echo "results: training_results/p3vlm_${NOTE}/eval_results/   log: $log"
