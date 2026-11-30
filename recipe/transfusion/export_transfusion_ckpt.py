#!/usr/bin/env python3
"""
Export a Transfusion Qwen3-VL Megatron checkpoint to HuggingFace format.

This script:
1. Auto-reads run_config.yaml from the checkpoint to detect params_dtype, fp8,
   pretrained_checkpoint, etc.
2. Loads the original HF Qwen3-VL config and patches its architecture name
   to "TransfusionQwen3VLForConditionalGeneration" so the bridge dispatch
   system routes to TransfusionQwen3VLBridge.
3. Uses AutoBridge to convert the Megatron ckpt → HF safetensors.

Usage:
    export PYTHONPATH=./3rdparty/Megatron-Bridge/src:./3rdparty/Megatron-Bridge/3rdparty/Megatron-LM:.:$PYTHONPATH

    # Auto-detect everything from run_config.yaml:
    python recipe/transfusion/export_transfusion_ckpt.py \
        --megatron-path ./output/Qwen3-VL-4B-Instruct_pretrain_10w \
        --hf-path ./exports/transfusion_qwen3vl_4b_hf

    # Override HF model path (if different from run_config.yaml):
    python recipe/transfusion/export_transfusion_ckpt.py \
        --megatron-path ./output/Qwen3-VL-4B-Instruct_pretrain_10w \
        --hf-path ./exports/transfusion_qwen3vl_4b_hf \
        --hf-model ./checkpoints/Qwen/Qwen3-VL-4B-Instruct

    注意: --megatron-path 可传 base 目录 (包含 run_config.yaml 和 iter_* 子目录)
    或直接传 iter_XXXX 子目录 (会向上查找 run_config.yaml)。
"""

import argparse
import glob
import json
import shutil
import sys
from pathlib import Path

import yaml

# ---- Register the transfusion bridge BEFORE importing AutoBridge ----
import model.transfusion.transfusion_qwen3vl_bridge  # noqa: F401

from megatron.bridge import AutoBridge


TRANSFUSION_ARCHITECTURE_DENSE = "TransfusionQwen3VLForConditionalGeneration"


def _detect_is_moe(hf_model_path: str) -> bool:
    """Detect whether the HF model is a MoE variant by inspecting config.json."""
    config_path = Path(hf_model_path) / "config.json"
    if not config_path.exists():
        return False
    with open(config_path, "r") as f:
        cfg = json.load(f)
    archs = cfg.get("architectures", []) or []
    if any("Moe" in a or "MoE" in a for a in archs):
        return True
    # Fallback: check text_config / top-level for num_experts
    text_cfg = cfg.get("text_config", {}) or {}
    if text_cfg.get("num_experts") or cfg.get("num_experts"):
        return True
    return False


def prepare_patched_hf_config(hf_model_path: str, output_dir: str) -> str:
    """
    Copy the original HF model directory and patch config.json to declare
    the Transfusion architecture so AutoBridge dispatches correctly.

    Returns the path to the patched temporary HF model directory.
    """
    transfusion_arch = TRANSFUSION_ARCHITECTURE_DENSE
    base_hf_class = "Qwen3VLForConditionalGeneration"

    hf_model_path = Path(hf_model_path)
    patched_dir = Path(output_dir) / "_patched_hf_config"
    patched_dir.mkdir(parents=True, exist_ok=True)

    # Copy essential files from original HF model
    for item in hf_model_path.iterdir():
        dest = patched_dir / item.name
        if item.is_file():
            shutil.copy2(item, dest)
        elif item.is_dir() and item.name != ".git":
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(item, dest)

    # Patch config.json: replace architectures with our custom name
    config_path = patched_dir / "config.json"
    with open(config_path, "r") as f:
        config = json.load(f)

    original_arch = config.get("architectures", [])
    config["architectures"] = [transfusion_arch]
    config["_original_architectures"] = original_arch

    config["auto_map"] = {
        "AutoModelForCausalLM": f"modeling_transfusion.{transfusion_arch}",
    }

    stub_path = patched_dir / "modeling_transfusion.py"
    stub_path.write_text(
        f"# Auto-generated stub for bridge dispatch\n"
        f"# This file allows save_artifacts to resolve the auto_map entry.\n"
        f"from transformers import {base_hf_class}\n"
        f"{transfusion_arch} = {base_hf_class}\n"
    )

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"Patched config.json: architectures={config['architectures']}")
    return str(patched_dir)


# ---------------------------------------------------------------------------
# Auto-detect config from checkpoint's run_config.yaml
# ---------------------------------------------------------------------------

def find_run_config(megatron_path: Path) -> Path:
    """Find run_config.yaml from the checkpoint directory.

    run_config.yaml is saved inside each iter_XXXX/ directory by Megatron.
    Search order:
      1. megatron_path 本身是 iter dir → 直接在其中查找
      2. megatron_path 是 base dir → 在最新的 iter_XXXX/ 中查找
      3. megatron_path 是 base dir 且根目录也有一份 → 作为兜底
    """
    # Case 1: megatron_path is an iter_* dir itself
    if megatron_path.name.startswith("iter_"):
        candidate = megatron_path / "run_config.yaml"
        if candidate.exists():
            return candidate

    # Case 2: megatron_path is a base dir, find latest iter_* subdir
    if megatron_path.is_dir():
        iter_dirs = sorted(
            [d for d in megatron_path.iterdir() if d.is_dir() and d.name.startswith("iter_")],
            key=lambda d: int(d.name.replace("iter_", "").lstrip("0") or "0"),
        )
        if iter_dirs:
            candidate = iter_dirs[-1] / "run_config.yaml"
            if candidate.exists():
                return candidate

    # Case 3: fallback — base dir root
    candidate = megatron_path / "run_config.yaml"
    if candidate.exists():
        return candidate

    return None


def parse_run_config(megatron_path: Path) -> dict:
    """Parse run_config.yaml and extract relevant export settings.

    Returns a dict with keys:
      - params_dtype: str (e.g. "torch.bfloat16")
      - fp8: str or None (e.g. "hybrid", None)
      - hf_model_path: str or None (pretrained_checkpoint path)
    """
    # run_config.yaml 通常在 iter_XXXX/ 目录内
    rc_path = find_run_config(megatron_path)

    if rc_path is None:
        print("WARNING: run_config.yaml not found, using CLI defaults")
        return {}

    print(f"Reading config from: {rc_path}")

    with open(rc_path, "r") as f:
        cfg = yaml.safe_load(f)

    result = {}
    model_cfg = cfg.get("model", {})

    # params_dtype: can be a string like "torch.bfloat16" or a dict with _target_
    params_dtype = model_cfg.get("params_dtype")
    if isinstance(params_dtype, dict) and "_target_" in params_dtype:
        result["params_dtype"] = params_dtype["_target_"]
    elif isinstance(params_dtype, str):
        result["params_dtype"] = params_dtype

    # fp8
    mixed_cfg = cfg.get("mixed_precision", {})
    fp8_val = mixed_cfg.get("fp8") or model_cfg.get("fp8")
    if fp8_val and fp8_val not in (None, "null", "None", False):
        result["fp8"] = str(fp8_val)
    else:
        result["fp8"] = None

    # HF model path (pretrained_checkpoint)
    ckpt_cfg = cfg.get("checkpoint", {})
    pretrained = ckpt_cfg.get("pretrained_checkpoint")
    if pretrained:
        result["hf_model_path"] = str(pretrained)

    # Also check hf_model_id
    hf_model_id = model_cfg.get("hf_model_id")
    if hf_model_id and "hf_model_path" not in result:
        result["hf_model_path"] = str(hf_model_id)

    return result


def main():
    """Export Transfusion Qwen3-VL Megatron checkpoint to HuggingFace format"""
    parser = argparse.ArgumentParser(
        description="Export Transfusion Qwen3-VL Megatron checkpoint to HuggingFace format"
    )
    parser.add_argument(
        "--hf-model", default=None,
        help="Path to original HuggingFace Qwen3-VL model (for config/tokenizer). "
             "If not specified, auto-detected from run_config.yaml."
    )
    parser.add_argument(
        "--megatron-path", required=True,
        help=(
            "Path to Megatron checkpoint directory. Can be either:\n"
            "  - Base dir (e.g., ./output/model_pretrain_10w) — auto-detects latest iter\n"
            "  - Iter dir (e.g., ./output/model_pretrain_10w/iter_0005000) — uses directly"
        )
    )
    parser.add_argument(
        "--hf-path", required=True,
        help="Output path for exported HuggingFace model"
    )
    parser.add_argument(
        "--no-strict", action="store_true",
        help="Allow source and target checkpoint to have different keys"
    )
    parser.add_argument(
        "--no-progress", action="store_true",
        help="Disable progress bar during export"
    )
    parser.add_argument(
        "--export-dtype", type=str, default=None,
        choices=["bf16", "fp16", "fp32"],
        help="Override export dtype. Auto-detected from run_config.yaml if omitted."
    )

    args = parser.parse_args()

    megatron_path = Path(args.megatron_path)
    if not megatron_path.exists():
        print(f"Error: Megatron path does not exist: {megatron_path}")
        return 1

    # ---- Auto-detect config from run_config.yaml ----
    run_cfg = parse_run_config(megatron_path)

    # Resolve HF model path
    hf_model_path = args.hf_model or run_cfg.get("hf_model_path")
    if not hf_model_path:
        print("Error: --hf-model not specified and could not be detected from run_config.yaml")
        return 1
    hf_model_path = Path(hf_model_path)
    if not hf_model_path.exists():
        print(f"Error: HF model path does not exist: {hf_model_path}")
        return 1

    # Resolve export dtype
    export_dtype_str = args.export_dtype
    if export_dtype_str is None:
        # Auto-detect from run_config.yaml
        cfg_dtype = run_cfg.get("params_dtype", "")
        if "bfloat16" in cfg_dtype:
            export_dtype_str = "bf16"
        elif "float16" in cfg_dtype:
            export_dtype_str = "fp16"
        else:
            export_dtype_str = None  # Keep checkpoint's native dtype

    # FP8 info
    fp8_mode = run_cfg.get("fp8")

    if _detect_is_moe(str(hf_model_path)):
        raise ValueError(
            f"{hf_model_path} is a mixture-of-experts model; only the dense "
            "Qwen3-VL backbone is supported"
        )

    print("======================================")
    print("  Transfusion Checkpoint Export")
    print("======================================")
    print(f"HF Model:       {hf_model_path}")
    print(f"Megatron Path:  {megatron_path}")
    print(f"Export Path:     {args.hf_path}")
    print(f"Params dtype:   {run_cfg.get('params_dtype', 'unknown')}")
    print(f"FP8 mode:       {fp8_mode or 'disabled'}")
    print(f"Export dtype:    {export_dtype_str or 'native (no conversion)'}")
    print("======================================")

    hf_path_out = Path(args.hf_path)
    hf_path_out.mkdir(parents=True, exist_ok=True)

    # Step 1: Prepare patched HF config
    patched_hf_path = prepare_patched_hf_config(str(hf_model_path), str(hf_path_out))
    print(f"Patched HF model config: {patched_hf_path}")

    # Step 2: Create bridge
    print("Creating AutoBridge with TransfusionQwen3VLBridge...")
    bridge = AutoBridge.from_hf_pretrained(patched_hf_path, trust_remote_code=True)

    # Step 3: Export
    print(f"Exporting: {megatron_path} -> {args.hf_path}")

    from megatron.bridge.training.model_load_save import temporary_distributed_context

    # Disable TransformerEngine's reset_parameters to avoid CUDA errors during
    # CPU-based export (gloo backend). TE's reset_parameters calls CUDA quantization
    # kernels that crash without a CUDA context. This is safe because the actual
    # weights are loaded from the checkpoint afterward — initialization is irrelevant.
    import transformer_engine.pytorch.module.base as _te_base
    _te_base.TransformerEngineBaseModule.reset_parameters = lambda self, *a, **kw: None

    import model.transfusion.transfusion_qwen3vl_provider as _provider_mod  # noqa: F401

    TRANSFUSION_PARAM_PREFIXES = (
        "time_embeddings.",
        "time_token.",
        "cheers_time_embeddings.",
        "diffusion_head_low.",
        "cheers_hi_gate.",
        "diffusion_head_high.",
    )
    TRANSFUSION_BUFFER_NAMES = (
        "vit_channel_mean",
        "vit_channel_std",
        "vit_stats_count",
    )

    # Resolve target dtype for export
    import torch
    DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    target_dtype = DTYPE_MAP.get(export_dtype_str)

    with temporary_distributed_context(backend="gloo"):
        megatron_model = bridge.load_megatron_model(
            str(megatron_path), wrap_with_ddp=False
        )

        # Verify dtype of loaded model for precision auditing
        print("\n" + "=" * 50)
        print("BEFORE CONVERSION: Megatron Model Dtypes")
        print("=" * 50)
        all_dtypes_before = {}
        transfusion_dtypes_before = {}
        for m in megatron_model:
            for name, param in m.named_parameters():
                dtype_str = str(param.dtype)
                all_dtypes_before[dtype_str] = all_dtypes_before.get(dtype_str, 0) + 1
                # Track transfusion params separately
                for prefix in TRANSFUSION_PARAM_PREFIXES:
                    if prefix in name:
                        transfusion_dtypes_before[dtype_str] = transfusion_dtypes_before.get(dtype_str, 0) + 1
                        break
            break

        # Print all dtypes
        print(f"All parameters dtype summary:")
        for dtype, count in sorted(all_dtypes_before.items()):
            print(f"  {dtype}: {count} params")

        print(f"\nTransfusion-specific params dtype summary:")
        for dtype, count in sorted(transfusion_dtypes_before.items()):
            print(f"  {dtype}: {count} params")

        # FP8 checkpoint: TE layers may store params as FP8 internally,
        # but after load + dequantize they should be in params_dtype.
        # Warn if unexpected dtypes are found.
        if fp8_mode and any("float8" in str(d) for d in all_dtypes_before.keys()):
            print("\n" + "!" * 20)
            print("WARNING: FP8 tensors detected in model parameters!")
            print("  The bridge's maybe_dequantize should handle this during export,")
            print("  but verify the exported safetensors are in the expected dtype.")
            print("!" * 20)
        print("=" * 50 + "\n")

        # Save standard Qwen3VL weights via bridge (transfusion params will be skipped)
        bridge.save_hf_pretrained(
            megatron_model, args.hf_path,
            show_progress=not args.no_progress,
            strict=not args.no_strict,
        )

        # Extract transfusion-specific weights from the loaded megatron model
        print("\n" + "=" * 50)
        print("Extracting transfusion-specific weights from Megatron model...")
        print("=" * 50)
        transfusion_state = {}
        transfusion_dtype_tracking = {}  # Track dtype changes during extraction
        for model in megatron_model:
            for name, param in model.named_parameters():
                for prefix in TRANSFUSION_PARAM_PREFIXES:
                    if prefix in name:
                        local_name = name.split(".")
                        for i, part in enumerate(local_name):
                            if any(part == p.rstrip(".") for p in TRANSFUSION_PARAM_PREFIXES):
                                hf_key = ".".join(local_name[i:])
                                original_dtype = str(param.data.dtype)
                                tensor = param.data.cpu()
                                after_dtype = str(tensor.dtype)
                                # Dequantize FP8 if needed
                                dequantized = False
                                if hasattr(tensor, 'dequantize'):
                                    before_dequant_dtype = after_dtype
                                    tensor = tensor.dequantize()
                                    after_dtype = str(tensor.dtype)
                                    dequantized = True
                                transfusion_state[hf_key] = tensor
                                # Track dtype info
                                dtype_key = f"{before_dequant_dtype} -> {after_dtype}"
                                if dequantized:
                                    dtype_key = f"{before_dequant_dtype} (dequant) -> {after_dtype}"
                                transfusion_dtype_tracking[dtype_key] = transfusion_dtype_tracking.get(dtype_key, 0) + 1
                                break
                        break
            for name, buf in model.named_buffers():
                for bname in TRANSFUSION_BUFFER_NAMES:
                    if name.endswith(bname):
                        hf_key = bname
                        transfusion_state[hf_key] = buf.data.cpu()
                        break

    # Convert to target dtype if specified
    if target_dtype is not None:
        print(f"Converting all weights to {target_dtype}...")
        _convert_safetensors_dtype(hf_path_out, target_dtype)
        # Also convert transfusion state
        for k in transfusion_state:
            if transfusion_state[k].is_floating_point():
                transfusion_state[k] = transfusion_state[k].to(target_dtype)

    # Print transfusion dtype conversion summary
    if transfusion_dtype_tracking:
        print("\nTransfusion params dtype conversion summary:")
        total_extracted = sum(transfusion_dtype_tracking.values())
        for dtype_change, count in sorted(transfusion_dtype_tracking.items()):
            percentage = count / total_extracted * 100
            print(f"  {dtype_change}: {count} params ({percentage:5.1f}%)")

    if transfusion_state:
        from safetensors.torch import save_file
        transfusion_path = hf_path_out / "transfusion_weights.safetensors"
        save_file(transfusion_state, str(transfusion_path))
        print(f"Saved {len(transfusion_state)} transfusion params to {transfusion_path}")
        for k, v in sorted(transfusion_state.items()):
            print(f"  {k}: {list(v.shape)}  dtype={v.dtype}")

        # Update the index file to include transfusion weights
        index_path = hf_path_out / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r") as f:
                index = json.load(f)
            for k in transfusion_state:
                index["weight_map"][k] = "transfusion_weights.safetensors"
            with open(index_path, "w") as f:
                json.dump(index, f, indent=2, ensure_ascii=False)
            print("Updated model.safetensors.index.json with transfusion weights")
    else:
        print("WARNING: No transfusion weights found in Megatron model!")

    # Step 4: Clean up patched config dir
    patched_dir = hf_path_out / "_patched_hf_config"
    if patched_dir.exists():
        shutil.rmtree(patched_dir)

    # Step 5: Restore original architecture in the exported config.json
    exported_config = hf_path_out / "config.json"
    if exported_config.exists():
        with open(exported_config, "r") as f:
            config = json.load(f)
        if "_original_architectures" in config:
            config["architectures"] = config.pop("_original_architectures")
        config.pop("auto_map", None)
        config["transfusion"] = True
        with open(exported_config, "w") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        print("Restored original architectures in exported config.json")

    print(f"\nExport complete: {args.hf_path}")

    # Final dtype verification
    _verify_exported_dtypes(hf_path_out)

    print("\nTo load the base LLM + vision weights:")
    print(f"  from transformers import Qwen3VLForConditionalGeneration")
    print(f"  model = Qwen3VLForConditionalGeneration.from_pretrained('{args.hf_path}', strict=False)")
    print("Transfusion-specific weights are also included in the safetensors files.")


def _convert_safetensors_dtype(output_dir: Path, target_dtype) -> None:
    """Convert all safetensors files in output_dir to the target dtype."""
    from safetensors.torch import load_file, save_file

    st_files = sorted(glob.glob(str(output_dir / "*.safetensors")))
    for fpath in st_files:
        tensors = load_file(fpath)
        converted = {}
        for k, v in tensors.items():
            if v.is_floating_point() and v.dtype != target_dtype:
                converted[k] = v.to(target_dtype)
            else:
                converted[k] = v
        save_file(converted, fpath)
    print(f"Converted {len(st_files)} safetensors files to {target_dtype}")


def _verify_exported_dtypes(output_dir: Path) -> None:
    """Print a dtype summary of all exported safetensors files."""
    from safetensors.torch import load_file

    st_files = sorted(glob.glob(str(output_dir / "*.safetensors")))
    if not st_files:
        return

    print("\n" + "=" * 50)
    print("AFTER CONVERSION: Exported Safetensors Dtypes")
    print("=" * 50)

    dtype_counts = {}
    transfusion_dtype_counts = {}
    total_params = 0
    for fpath in st_files:
        tensors = load_file(fpath)
        for k, v in tensors.items():
            dt = str(v.dtype)
            dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
            # Track transfusion params separately
            if k.startswith(("time_embeddings", "time_token", "cheers_time_embeddings",
                           "diffusion_head_low", "cheers_hi_gate", "diffusion_head_high",
                           "vit_channel")):
                transfusion_dtype_counts[dt] = transfusion_dtype_counts.get(dt, 0) + 1
            total_params += 1

    # Print all dtypes
    print(f"\nAll tensors dtype summary ({total_params} total):")
    for dt, count in sorted(dtype_counts.items()):
        percentage = count / total_params * 100
        print(f"  {dt}: {count:6d} tensors ({percentage:5.1f}%)")

    # Print transfusion-specific dtypes
    if transfusion_dtype_counts:
        total_transfusion = sum(transfusion_dtype_counts.values())
        print(f"\nTransfusion-specific tensors dtype summary ({total_transfusion} total):")
        for dt, count in sorted(transfusion_dtype_counts.items()):
            percentage = count / total_transfusion * 100
            print(f"  {dt}: {count:6d} tensors ({percentage:5.1f}%)")

    # Warn if FP8 dtypes found
    if any("float8" in dt for dt in dtype_counts.keys()):
        print("\n" + "!" * 20)
        print("WARNING: FP8 dtypes found in exported safetensors!")
        print("  This means dequantization may have failed.")
        print("  Expected dtypes: torch.bfloat16, torch.float16, or torch.float32")
        print("!" * 20)

    print("=" * 50 + "\n")


if __name__ == "__main__":
    sys.exit(main())
