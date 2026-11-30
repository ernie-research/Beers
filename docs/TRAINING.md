# Training Beers

Training code for Beers, a unified multimodal model that handles
image understanding, text-to-image generation and image editing in a single
transformer. The Qwen3-VL-4B-Instruct backbone is extended with
a two-level pixel prediction head and a gated detail residual (HiGate), and trained with
[Megatron-Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge) /
[Megatron-LM](https://github.com/NVIDIA/Megatron-LM) on
[Megatron-Energon](https://github.com/NVIDIA/Megatron-Energon) datasets.

All commands below are run from the repository root. All data is read from the
local filesystem.

## Repository layout

```
data/transfusion/        data pipeline: sample cookers, task encoder, multi-stream scheduler
model/transfusion/       model: diffusion heads, HiGate, training step, losses
recipe/transfusion/      training entry point, model recipe, checkpoint export
recipe/transfusion/conf/ training configs, one YAML per stage
recipe/transfusion/probs/ example data-stream (Metadataset) YAMLs
scripts/                 train.sh, convert_hf_to_megatron.sh
tools/                   build_energon_dataset.py, check_dataset.py
docs/DATA.md             data format and preparation
3rdparty/Megatron-Bridge vendored Megatron-Bridge and Megatron-LM (modified, see below)
```

## Installation

A CUDA GPU environment with PyTorch and NVIDIA Transformer Engine is required;
the NGC PyTorch container provides both.

```bash
pip install -r requirements.txt
```

Megatron-Bridge and Megatron-LM are **vendored** under `3rdparty/` and contain
modifications this project depends on (FlashMask-style attention masks, the
Qwen3-VL bridge). Do not replace them with the upstream pip packages. The
scripts in `scripts/` put them on `PYTHONPATH`; when calling Python directly:

```bash
export PYTHONPATH=$PWD:$PWD/3rdparty/Megatron-Bridge/src:$PWD/3rdparty/Megatron-Bridge/3rdparty/Megatron-LM:$PYTHONPATH
```

### FlashMask (recommended for real training)

Images use bidirectional attention inside a causal sequence, and several
samples are packed into one sequence. This mask is passed as FlashMask
`startend_row_indices`.

* With a FlashMask kernel available and `model.use_flashmask: true`, the sparse
  kernel is used.
* Otherwise the code falls back to an equivalent dense-mask attention and
  prints a warning. The result is the same mask, but an `L x L` attention
  matrix is materialised per head, so memory and time grow quadratically with
  `dataset.seq_length`. It is meant for debugging and small runs; reduce
  `dataset.seq_length` when using it.

The kernel is looked up as `flashmask_interface` (SM90) or
`flash_mask.cute.interface` (SM100), see
`3rdparty/Megatron-Bridge/3rdparty/Megatron-LM/megatron/core/transformer/attention.py`.
[PaddlePaddle/FlashMask](https://github.com/PaddlePaddle/FlashMask) is the
public implementation (`FLASHMASK_FRAMEWORK=torch` for PyTorch; Hopper and
Blackwell GPUs). Its package is named `flashmask`, which differs from the
module names above, and this combination has **not** been tested: expect to
adapt the import in `_init_flashmask()`.

## Quick start

### 1. Pretrained weights

Download a Qwen3-VL checkpoint and convert it to the Megatron format:

```bash
huggingface-cli download Qwen/Qwen3-VL-4B-Instruct --local-dir pretrained/Qwen3-VL-4B-Instruct
bash scripts/convert_hf_to_megatron.sh pretrained/Qwen3-VL-4B-Instruct \
                                       pretrained/Qwen3-VL-4B-Instruct-megatron
```

The configs expect both directories: `transfusion.hf_path` (HF directory, used
for the model config, tokenizer and image processor) and
`checkpoint.pretrained_checkpoint` (Megatron directory, the initial weights).

### 2. Data

Convert JSONL annotations plus local images into Energon datasets and describe
each data stream in a Metadataset YAML - see [DATA.md](DATA.md):

```bash
python tools/build_energon_dataset.py --input t2i.jsonl --image-root /data/images \
    --task-type generation --output-dir /data/datasets/my_t2i

cp recipe/transfusion/probs/generation.example.yaml recipe/transfusion/probs/generation.yaml
# edit the paths, then verify:
python tools/check_dataset.py --data-config recipe/transfusion/probs/generation.yaml \
    --stream generation --hf-path pretrained/Qwen3-VL-4B-Instruct
```

Point `transfusion.data_streams` in the training config to your YAML files.

### 3. Train

```bash
# single node, all visible GPUs
CONFIG_FILE=recipe/transfusion/conf/hi-umm/stage1.yaml bash scripts/train.sh

# multi node: same command on every node with its own NODE_RANK
NNODES=4 NODE_RANK=0 MASTER_ADDR=<rank-0 host> \
CONFIG_FILE=recipe/transfusion/conf/hi-umm/stage1.yaml bash scripts/train.sh
```

Any config value can be overridden on the command line (Hydra syntax):

```bash
bash scripts/train.sh train.train_iters=100 dataset.seq_length=2048 \
    transfusion.hf_path=/models/Qwen3-VL-4B-Instruct \
    'transfusion.batch_schedule={generation:8}'
```

A small run to check an installation (1 GPU, stage 1):

```bash
GPUS_PER_NODE=1 bash scripts/train.sh train.train_iters=4 \
    train.global_batch_size=2 dataset.global_batch_size=2 \
    'transfusion.batch_schedule={generation:2}' \
    dataset.seq_length=2048 dataset.num_workers=2 checkpoint.save_interval=2
```

## Training stages

Configs live in `recipe/transfusion/conf/hi-umm/`. Only the dense
Qwen3-VL-4B-Instruct backbone is supported; mixture-of-experts checkpoints are
rejected at start-up.

| Config | Initialised from | Trainable | Data streams | Generation resolution (pixels) |
| --- | --- | --- | --- | --- |
| `stage1.yaml` | converted Qwen3-VL | new modules only (LM and ViT frozen) | generation | 256² - 512² |
| `stage2.yaml` | stage 1 | everything | text, understanding, generation | 256² - 512² |
| `stage3.yaml` | stage 2 | everything | text, understanding, generation | 256² - 1024² |
| `stage4.yaml` | stage 3 | everything | text, understanding, generation | 512² - 1024² |
| `stage4-edit.yaml` | stage 4 | everything | text, understanding, generation, editing | 512² - 1024² |
| `stage_sft.yaml` | stage 4 | everything | text, understanding, generation | 512² - 1024² |

The released configs keep the original hyper-parameters, which target a large
cluster (`global_batch_size: 512`, `seq_length` up to 8192). `train_iters`,
`batch_schedule` (micro-batches per stream per round; in the released configs
it adds up to `global_batch_size`), learning rates and data mixes are starting points to
adapt to your data and hardware.

### Checkpoints: resume vs. next stage

* **Resume an interrupted run**: set `checkpoint.load` to the same directory as
  `checkpoint.save` and `load_optim: true`. The latest checkpoint, optimizer
  state and data-loader position are restored. `dataset.dataloader_save` must
  equal `checkpoint.save`.
* **Start the next stage**: `checkpoint.load` = previous stage's `save`
  directory with `finetune: true` and `load_optim: false` (already set in the
  stage 2+ configs). Weights are loaded; the iteration counter and optimizer
  start fresh.

### Hardware notes

* `mixed_precision: bf16_with_fp8_current_scaling_mixed` needs GPUs with FP8
  support; use `bf16_mixed` otherwise.
* `dataset.num_workers` must be at least the number of data streams, and every
  dataset needs enough samples to give each data-loader worker of each GPU at
  least one.
* Once the language model is unfrozen (stage 2+), saving a checkpoint gathers
  the full optimizer state on every GPU. With the 4B backbone on 80 GB GPUs
  this ran out of memory at checkpoint time with 2 and 4 GPUs and worked with
  8, because the per-GPU optimizer shard shrinks as GPUs are added.

## Exporting a checkpoint to HuggingFace format

```bash
python recipe/transfusion/export_transfusion_ckpt.py \
    --megatron-path outputs/hi-umm-stage4 \
    --hf-path exports/hi-umm-stage4-hf
```

## Third-party code

`3rdparty/Megatron-Bridge` (including `3rdparty/Megatron-LM`) is a modified
copy of the NVIDIA projects, distributed under their Apache-2.0 licenses (see
the `LICENSE` files in those directories).
