#!/usr/bin/env bash
# Minimal paper core: Proposed on CIFAR-10 (α=0.1, seed 7777)
set -eu
cd "$(dirname "$0")/.."
GPU="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate || true
  PYDIR="$(echo .venv/lib/python*/site-packages)"
  if [[ -d "${PYDIR}/nvidia/nvjitlink/lib" ]]; then
    export LD_LIBRARY_PATH="${PYDIR}/nvidia/nvjitlink/lib:${PYDIR}/nvidia/cusparse/lib:${LD_LIBRARY_PATH:-}"
  fi
fi
mkdir -p exp_output/cagan_c10_proposed_s7777
echo "[$(date '+%F %T')] START proposed CIFAR-10"
CUDA_VISIBLE_DEVICES="${GPU}" python -u main.py \
  --params ./configs/cifar/cagan_c10_ablate_no_gft.yaml \
  --name cagan_proposed \
  --seed 7777 \
  -o exp_output/cagan_c10_proposed_s7777
echo "[$(date '+%F %T')] DONE"
