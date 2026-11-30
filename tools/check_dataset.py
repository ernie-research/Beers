#!/usr/bin/env python3
"""Run a few batches of a data stream through the real training data pipeline.

Use this before launching a training job to confirm that a Metadataset YAML,
its Energon datasets and the local image files are readable.  It builds the
same ``TransfusionTaskEncoder`` as training (tokenizer + image processor from
``--hf-path``), loads ``--num-batches`` packed batches on the CPU and prints
their shapes.  No GPU and no model weights are required.

Example::

    python tools/check_dataset.py \\
        --data-config recipe/transfusion/probs/generation.example.yaml \\
        --stream generation --hf-path ./pretrained/Qwen3-VL-4B-Instruct
"""

import argparse
import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (
    _REPO_ROOT / "3rdparty" / "Megatron-Bridge" / "3rdparty" / "Megatron-LM",
    _REPO_ROOT / "3rdparty" / "Megatron-Bridge" / "src",
    _REPO_ROOT,
):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-config", required=True,
                        help="Metadataset YAML or a single Energon dataset directory")
    parser.add_argument("--hf-path", required=True,
                        help="HuggingFace Qwen3-VL directory (tokenizer + preprocessor_config.json)")
    parser.add_argument(
        "--stream", default="generation",
        choices=["generation", "understanding", "text", "editing", "interleaved",
                 "masked_i2i"],
        help="Data stream name, as used under transfusion.data_streams",
    )
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--seq-length", type=int, default=8192)
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--packing-buffer-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--gen-min-pixels", type=int, default=65536)
    parser.add_argument("--gen-max-pixels", type=int, default=262144)
    parser.add_argument("--und-min-pixels", type=int, default=50176)
    parser.add_argument("--und-max-pixels", type=int, default=4194304)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")

    import torch
    from megatron.energon import WorkerConfig, get_loader, get_train_dataset
    from transformers import AutoTokenizer, Qwen2VLImageProcessor

    from data.transfusion.transfusion_task_encoder import TransfusionTaskEncoder

    tokenizer = AutoTokenizer.from_pretrained(args.hf_path)
    image_processor = Qwen2VLImageProcessor.from_pretrained(args.hf_path)
    task_encoder = TransfusionTaskEncoder(
        tokenizer=tokenizer,
        image_processor=image_processor,
        gen_min_pixels=args.gen_min_pixels,
        gen_max_pixels=args.gen_max_pixels,
        und_min_pixels=args.und_min_pixels,
        und_max_pixels=args.und_max_pixels,
        packing_seq_length=args.seq_length,
        i2i_stream=(
            args.stream if args.stream in TransfusionTaskEncoder.I2I_STREAMS else None
        ),
    )

    worker_config = WorkerConfig.default_worker_config(args.num_workers)
    dataset = get_train_dataset(
        args.data_config,
        batch_size=args.micro_batch_size,
        task_encoder=task_encoder,
        worker_config=worker_config,
        packing_buffer_size=args.packing_buffer_size,
        split_part="train",
        shuffle_buffer_size=None,
        max_samples_per_sequence=None,
    )
    loader = get_loader(dataset, worker_config=worker_config)

    seen = 0
    for batch in loader:
        seen += 1
        summary = []
        for name in ("tokens", "labels", "startend_row_indices", "pixel_values", "image_grid_thw"):
            value = batch.get(name)
            if isinstance(value, torch.Tensor):
                summary.append(f"{name}={tuple(value.shape)}")
        for name in ("num_images", "num_gen_images", "num_und_images", "num_edit_images"):
            value = batch.get(name)
            if value is not None:
                summary.append(f"{name}={int(value)}")
        print(f"batch {seen}: " + ", ".join(summary))
        if seen == 1:
            tokens = batch["tokens"][0]
            text = tokenizer.decode(tokens[:200].tolist(), skip_special_tokens=False)
            print("  first tokens: " + text.replace("\n", "\\n")[:300])
        if seen >= args.num_batches:
            break

    if seen == 0:
        print("ERROR: the data pipeline produced no batch; check the warnings above "
              "(missing images, wrong image_root, malformed samples).")
        return 1
    print(f"OK: loaded {seen} batch(es) from stream '{args.stream}'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
