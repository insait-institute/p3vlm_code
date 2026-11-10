#!/bin/bash
# =============================================================================
#  p3vlm environment setup
#
#  1. creates the conda/micromamba env from environment.yml
#  2. pip-installs requirements.txt (torch 2.4 cu124, transformers 4.57, spconv, ...)
#  3. installs flash-attn (prebuilt wheel) and compiles the SceneSplat CUDA
#     extensions pointops / pointgroup_ops
#
#  Usage (from the repo root; no GPU needed to build):
#     bash scripts/setup_env.sh
#
#  Requirements: micromamba (or conda), a CUDA 12.4 toolkit, gcc/g++ <= 13
#  (nvcc 12.4 rejects newer compilers; tested with gcc 10.5).
#
#  Overrides (env vars):
#     ENV_NAME              env name                         (default: p3vlm)
#     CUDA_HOME             CUDA 12.4 toolkit                (default: /usr/local/cuda)
#     GCC_DIR               dir with bin/gcc, bin/g++        (default: use gcc/g++ on PATH)
#     TORCH_CUDA_ARCH_LIST  GPU arch to compile for          (default: 9.0 = H100/H200;
#                           8.0 = A100, 8.6 = RTX A6000/3090, 8.9 = L40/4090)
# =============================================================================
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_NAME="${ENV_NAME:-p3vlm}"
MAMBA="${MAMBA:-$(command -v micromamba || command -v mamba || command -v conda || true)}"
[ -n "$MAMBA" ] || { echo "FATAL: need micromamba, mamba or conda on PATH"; exit 1; }

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -n "${GCC_DIR:-}" ]; then
  export CC="$GCC_DIR/bin/gcc" CXX="$GCC_DIR/bin/g++"
fi
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"

CU124_IDX="https://download.pytorch.org/whl/cu124"
# flash-attn git HEAD targets compute_120 and fails to build with CUDA 12.4 -> use the
# prebuilt wheel for torch 2.4 / cu12 / cp310 (see docs/TROUBLESHOOTING.md).
FLASH_ATTN_WHL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"

RUN="$MAMBA run -n $ENV_NAME"
declare -a RESULTS
step() { local name="$1"; shift; echo; echo "########## $name ##########"
         if "$@"; then RESULTS+=("OK   : $name"); else RESULTS+=("FAIL : $name"); fi; }

echo "repo=$REPO env=$ENV_NAME mamba=$MAMBA CUDA_HOME=$CUDA_HOME arch=$TORCH_CUDA_ARCH_LIST CC=${CC:-$(command -v gcc)}"
[ -x "$CUDA_HOME/bin/nvcc" ] || { echo "FATAL: nvcc not found at $CUDA_HOME/bin/nvcc (set CUDA_HOME)"; exit 1; }

# 1) conda env
if $MAMBA env list | grep -qE "(^|[[:space:]/])$ENV_NAME([[:space:]]|$)"; then
  echo "env '$ENV_NAME' exists - skipping creation (remove it to rebuild)"
else
  YES=""; case "$(basename "$MAMBA")" in micromamba|mamba) YES="-y";; esac
  $MAMBA env create $YES -n "$ENV_NAME" -f "$REPO/environment.yml" || { echo "FATAL: env creation failed"; exit 1; }
fi

# 2) pip requirements (fall back to per-package installs so one failure cannot block the rest)
install_requirements() {
  $RUN pip install -r "$REPO/requirements.txt" && return 0
  echo ">>> bulk install failed; retrying package by package"
  local rc=0 line
  while IFS= read -r line; do
    line="${line%%#*}"; line="$(echo "$line" | xargs)"
    [ -z "$line" ] && continue; case "$line" in --*) continue;; esac
    $RUN pip install --extra-index-url "$CU124_IDX" \
        --find-links https://data.pyg.org/whl/torch-2.4.0+cu124.html "$line" || rc=1
  done < "$REPO/requirements.txt"
  return $rc
}
step "pip install -r requirements.txt" install_requirements
step "flash-attn (prebuilt wheel)" $RUN pip install "$FLASH_ATTN_WHL"

# 3) SceneSplat CUDA extensions
step "compile pointops"       $RUN pip install "$REPO/model/scenesplat_orig/libs/pointops" --no-build-isolation
step "compile pointgroup_ops" $RUN pip install "$REPO/model/scenesplat_orig/libs/pointgroup_ops" --no-build-isolation

echo; echo "================ SUMMARY ================"
for r in "${RESULTS[@]}"; do echo "  $r"; done
echo "Verify (on a GPU node):  $MAMBA run -n $ENV_NAME python scripts/verify_env.py"
