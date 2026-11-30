#!/usr/bin/env bash
# Launch hi-umm (Cheers V2, Qwen3-VL-4B backbone) training with torchrun.
#
# Usage:
#   bash scripts/train.sh [extra args / config overrides passed to the entry script]
#
# Environment variables:
#   CONFIG_FILE     YAML config (default: recipe/transfusion/conf/hi-umm/stage1.yaml)
#   GPUS_PER_NODE   processes per node (default: number of visible GPUs)
#   NNODES          number of nodes (default: 1)
#   NODE_RANK       rank of this node, 0..NNODES-1 (default: 0)
#   MASTER_ADDR     address of the rank-0 node (default: localhost)
#   MASTER_PORT     rendezvous port (default: 29500)
#
# Single node, 8 GPUs:
#   CONFIG_FILE=recipe/transfusion/conf/hi-umm/stage1.yaml bash scripts/train.sh
#
# Multi node (run the same command on every node, changing NODE_RANK):
#   NNODES=4 NODE_RANK=0 MASTER_ADDR=10.0.0.1 bash scripts/train.sh
#
# Config overrides (OmegaConf dot-list, forwarded to the entry script):
#   bash scripts/train.sh train.train_iters=100 checkpoint.save=./outputs/debug/
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Use the Megatron-Bridge / Megatron-LM versions vendored in this repository.
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/3rdparty/Megatron-Bridge/src:${REPO_ROOT}/3rdparty/Megatron-Bridge/3rdparty/Megatron-LM:${PYTHONPATH:-}"

CONFIG_FILE="${CONFIG_FILE:-${REPO_ROOT}/recipe/transfusion/conf/hi-umm/stage1.yaml}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-29500}"

if [[ -z "${GPUS_PER_NODE:-}" ]]; then
    GPUS_PER_NODE="$(python -c 'import torch; print(torch.cuda.device_count())')"
fi
if [[ "${GPUS_PER_NODE}" -lt 1 ]]; then
    echo "No GPU detected; set GPUS_PER_NODE explicitly." >&2
    exit 1
fi
if [[ ! -f "${CONFIG_FILE}" ]]; then
    echo "Config file not found: ${CONFIG_FILE}" >&2
    exit 1
fi

echo "config:        ${CONFIG_FILE}"
echo "nodes:         ${NNODES} (this node: rank ${NODE_RANK})"
echo "gpus per node: ${GPUS_PER_NODE}"
echo "master:        ${MASTER_ADDR}:${MASTER_PORT}"

exec torchrun \
    --nproc_per_node="${GPUS_PER_NODE}" \
    --nnodes="${NNODES}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    recipe/transfusion/pretrain_transfusion_model.py \
    --config-file "${CONFIG_FILE}" \
    "$@"
