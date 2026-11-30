#!/usr/bin/env bash
# Convert a HuggingFace Qwen3-VL checkpoint to the Megatron format used by
# `checkpoint.pretrained_checkpoint`.
#
# Usage:
#   bash scripts/convert_hf_to_megatron.sh <hf_model_dir_or_id> <output_dir>
# Example:
#   bash scripts/convert_hf_to_megatron.sh ./pretrained/Qwen3-VL-4B-Instruct \
#                                          ./pretrained/Qwen3-VL-4B-Instruct-megatron
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <hf_model_dir_or_id> <output_dir>" >&2
    exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/3rdparty/Megatron-Bridge/src:${REPO_ROOT}/3rdparty/Megatron-Bridge/3rdparty/Megatron-LM:${PYTHONPATH:-}"

exec python "${REPO_ROOT}/3rdparty/Megatron-Bridge/scripts/import_hf_ckpt.py" \
    --model-id "$1" --output-path "$2" "${@:3}"
