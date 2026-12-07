#!/bin/bash
set -euo pipefail

# Train a nanochat GPT model on a 4-chip Cloud TPU v6e-4 (Trillium, ct6e-standard-4t) VM
# using TorchTPU (torch_tpu + tpu_dist backend) in native bfloat16 precision.
#
# Prerequisites:
#   Activate your Python 3.12+ virtualenv that has `torch_tpu` and nanochat's non-CUDA
#   dependencies installed (do NOT run `uv sync --extra gpu` on a TPU VM).
#
# Example launch:
#   source /mnt/disks/data/tpu_venv/bin/activate
#   WANDB_RUN=v6e-4-speedrun bash runs/speedrun_tpu_v6e.sh

export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"

# Share compiled TPU executables across ranks on the same host via Tier-2 /dev/shm cache
export TORCH_TPU_TIER2_COMPILATION_CACHE="${TORCH_TPU_TIER2_COMPILATION_CACHE:-nanochat_v6e}"
mkdir -p "/dev/shm/torch_tpu_cache/${TORCH_TPU_TIER2_COMPILATION_CACHE}"

WANDB_RUN="${WANDB_RUN:-dummy}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# -----------------------------------------------------------------------------
# Tokenizer & Dataset (same as runs/speedrun.sh)
"$PYTHON_BIN" -m nanochat.dataset -n 8
"$PYTHON_BIN" -m nanochat.dataset -n 170 &
DATASET_DOWNLOAD_PID=$!
"$PYTHON_BIN" -m scripts.tok_train
"$PYTHON_BIN" -m scripts.tok_eval

echo "Waiting for dataset download to complete..."
wait "$DATASET_DOWNLOAD_PID"

# -----------------------------------------------------------------------------
# Populate mandatory TorchTPU distributed launch environment before torchrun:
# exports TORCH_TPU_TOPOLOGY, TORCH_TPU_SLICEBUILDER_ADDRESSES, WORLD_SIZE, NODE_RANK, etc.
eval "$("$PYTHON_BIN" -m torch.tpu.distributed | sed 's/^/export /')"
NPROC_PER_NODE="${NPROC_PER_NODE:-${WORLD_SIZE:-4}}"
export TORCH_TPU_DEVICES_PER_HOST="${TORCH_TPU_DEVICES_PER_HOST:-$NPROC_PER_NODE}"
# Disable PyTorch's on-disk AOTAutograd/Inductor caches (which don't key on TPU topology/XLA flags);
# TorchDynamo's in-memory cache and TorchTPU's Tier-2 /dev/shm XLA cache remain active.
export TORCH_COMPILE_FORCE_DISABLE_CACHES="${TORCH_COMPILE_FORCE_DISABLE_CACHES:-1}"
# Enable Pallas ragged_paged_attention for TPU KV-cache decode (default ON; set to 0 for static masked SDPA)
export NANOCHAT_TPU_PAGED_ATTENTION="${NANOCHAT_TPU_PAGED_ATTENTION:-1}"
# Phase 3.6 compiled in-graph MuonAdamW (WS5) + fused final micro-step/optimizer (WS6)
# Note: set NANOCHAT_TPU_FUSED_FINAL_OPT=0 when scaling to d32 (2.82B) to save ~4.3 GiB HBM stack.
export NANOCHAT_TPU_COMPILED_OPTIM="${NANOCHAT_TPU_COMPILED_OPTIM:-1}"
export NANOCHAT_TPU_FUSED_FINAL_OPT="${NANOCHAT_TPU_FUSED_FINAL_OPT:-1}"
echo "Launching distributed TPU v6e training with NPROC_PER_NODE=${NPROC_PER_NODE} (TORCH_TPU_TOPOLOGY=${TORCH_TPU_TOPOLOGY:-unset})"

# -----------------------------------------------------------------------------
# Base model pretraining (native BF16 on TPU v6e; --fp8 disabled on v6e)
# d24 (1.384B params, vocab=32768) fits within 32 GiB HBM at device-batch-size=4 with WS1 chunked CE,
# WS4 compiled grad_accum, and WS5/WS6 compiled optimizer fusion; total-batch-size=524288 (ga=8 on v6e-8)
# matches nanochat's B_REF and halves collective/optimizer overhead per token.
# SSSL sliding-window attention is accelerated by Pallas Splash Attention (torch.tpu.ops.splash_sdpa).
torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" -m scripts.base_train -- \
  --device-type=tpu \
  --depth=24 \
  --target-param-data-ratio=8 \
  --device-batch-size=4 \
  --total-batch-size=524288 \
  --window-pattern=SSSL \
  --log-every=5 \
  --run="$WANDB_RUN"

# Evaluate base model
torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" -m scripts.base_eval -- \
  --device-type=tpu \
  --device-batch-size=4

# -----------------------------------------------------------------------------
# Supervised fine-tuning (SFT) & evaluation
torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" -m scripts.chat_sft -- \
  --device-type=tpu \
  --device-batch-size=4 \
  --run="$WANDB_RUN"

torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" -m scripts.chat_eval -- \
  --device-type=tpu \
  -i sft
