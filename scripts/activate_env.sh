# Source from the repo root:  source scripts/activate_env.sh
# Activates the env and sets the runtime variables p3vlm needs.
ENV_NAME="${ENV_NAME:-p3vlm}"
P3VLM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# the vendored SceneSplat code imports `pointcept` as a top-level package
export PYTHONPATH="$P3VLM_ROOT:$P3VLM_ROOT/model/scenesplat_orig:$P3VLM_ROOT/evaluator${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if command -v micromamba >/dev/null; then eval "$(micromamba shell hook --shell bash)"; micromamba activate "$ENV_NAME"
else eval "$(conda shell.bash hook)"; conda activate "$ENV_NAME"; fi
echo "activated $ENV_NAME | PYTHONPATH=$PYTHONPATH"
