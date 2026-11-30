#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.

"""
Transfusion 架构的预训练入口脚本。
基于 Megatron Bridge 与 YAML 动态配置。
"""

import argparse
import hashlib
import logging
import os
import sys
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import yaml

# 确保 multiprocessing.spawn 子进程也能找到项目模块
# (Megatron checkpoint save 使用 spawn context 创建 Manager,
#  子进程会重新导入此文件, 需要项目根目录在 sys.path 中)
_project_root = str(Path(__file__).resolve().parents[2])
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from omegaconf import OmegaConf

# 1. 导入基础的配方 (使用原版 Qwen 作为打底配置)
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.pretrain import pretrain
from megatron.bridge.training.utils.omegaconf_utils import (
    apply_overrides,
    create_omegaconf_dict_config,
    parse_hydra_overrides,
)

# 2. 💥 导入咱们辛辛苦苦写好的 "三位一体" 核心组件！
# (请根据你的实际目录结构调整 import 路径)
from data.transfusion.transfusion_task_encoder import TransfusionTaskEncoder
from model.transfusion.transfusion_step import TransfusionForwardStep
from model.transfusion.transfusion_qwen3vl_provider import (
    TransfusionQwen3VLProvider,
)
# Register exported Transfusion HF architectures before AutoBridge inspects hf_path.
import model.transfusion.transfusion_qwen3vl_bridge  # noqa: F401,E402
from recipe.transfusion.transfusion_qwen3vl_model import (
    qwen3_vl_4b_finetune_config,
)

logger = logging.getLogger(__name__)

# 指向咱们专属的 Transfusion YAML 配置文件
SCRIPT_DIR = Path(__file__).parent.resolve()
DEFAULT_CONFIG_FILE = SCRIPT_DIR / "conf" / "hi-umm" / "stage1.yaml"

_FORWARD_STEP_KEYS = (
    "diff_loss_weight",
    "hi_gate_monitor_enabled",
    "hi_gate_monitor_step",
    "hi_gate_monitor_output_dir",
)

_TRAINING_SIGNATURE_KEYS = (
    "hf_path",
    "tokenizer_model",
    "gen_min_pixels",
    "gen_max_pixels",
    "gen_max_native_pixels",
    "und_min_pixels",
    "und_max_pixels",
    "cfg_drop_rate",
    "editing_cfg_drop_rate",
    "square_crop",
    "enable_und_bidirection",
    "enable_think",
    "editing_encode_type",
    "vision_lr",
    "vision_min_lr",
    "diff_loss_weight",
    "edit_diff_loss_weight",
)


def _to_dict(config: Any) -> Dict[str, Any]:
    """Resolve one optional OmegaConf section to a plain dictionary."""
    if config is None:
        return {}
    value = OmegaConf.to_container(config, resolve=True)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"Expected a mapping configuration, got {type(value).__name__}")
    return value


def _extract_recipe_kwargs(config: Any) -> Dict[str, Any]:
    """Collect values that must exist before the recipe builds its providers."""
    transfusion_cfg = _to_dict(config.get("transfusion"))
    dataset_cfg = _to_dict(config.get("dataset"))
    train_cfg = _to_dict(config.get("train"))
    for key in (
        "seq_length",
        "dataloader_save",
        "num_workers",
        "packing_buffer_size",
        "shuffle_buffer_size",
        "dataloader_resume_mode",
    ):
        if key in dataset_cfg:
            transfusion_cfg.setdefault(key, dataset_cfg[key])
    for key in ("train_iters", "global_batch_size", "micro_batch_size"):
        if key in train_cfg:
            transfusion_cfg.setdefault(key, train_cfg[key])
    return transfusion_cfg


def _preview_with_cli_overrides(yaml_conf: Any, cli_overrides: list[str]) -> Any:
    """Return a copy of the YAML config with the CLI overrides applied.

    Only used to read the recipe arguments before the first recipe build.
    Overrides are applied one by one; an override whose key is absent from the
    YAML is added, and one that cannot be applied here (for example a standard
    field that only exists in the recipe defaults) is left to the full parse
    in ``main``, which reports genuine errors.
    """
    if not cli_overrides:
        return yaml_conf
    preview = OmegaConf.create(OmegaConf.to_container(yaml_conf, resolve=False))
    for override in cli_overrides:
        for candidate in (override, "+" + override):
            try:
                preview = parse_hydra_overrides(preview, [candidate])
                break
            except Exception:
                continue
    OmegaConf.set_struct(preview, False)
    return preview


def _split_forward_step_kwargs(
    transfusion_cfg: Dict[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    recipe_cfg = dict(transfusion_cfg)
    forward_cfg = {
        key: recipe_cfg.pop(key)
        for key in _FORWARD_STEP_KEYS
        if key in recipe_cfg
    }
    return recipe_cfg, forward_cfg


def _build_training_signature(
    transfusion_cfg: Dict[str, Any],
    scheduler_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Capture custom training semantics omitted by ConfigContainer."""
    signature = {
        key: _normalize_resume_value(transfusion_cfg.get(key))
        for key in _TRAINING_SIGNATURE_KEYS
    }
    # This optional data filter was added after older checkpoints may have been
    # created.  Omit its disabled default so those checkpoints remain exactly
    # resumable; an explicitly configured limit is still part of the signature.
    if transfusion_cfg.get("gen_max_native_pixels") is None:
        signature.pop("gen_max_native_pixels", None)
    signature["scheduler_config"] = _normalize_resume_value(
        scheduler_config or {}
    )
    # This option was added after older checkpoints were created.  The default
    # is enabled, so only record the non-default value; omitted/explicit-true
    # configs remain compatible with checkpoints from before this option.
    if "enable_generation_instruction" in transfusion_cfg and not transfusion_cfg[
        "enable_generation_instruction"
    ]:
        signature["enable_generation_instruction"] = False
    # Added with the masked_i2i stream; recorded only when configured so
    # older checkpoints without it stay resumable.
    if transfusion_cfg.get("masked_i2i"):
        signature["masked_i2i"] = _normalize_resume_value(transfusion_cfg["masked_i2i"])
    # Non-default only, so checkpoints created before this option stay resumable.
    if transfusion_cfg.get("editing_drop_trailing_clean_copy"):
        signature["editing_drop_trailing_clean_copy"] = True
    # Editing degradation augmentation: recorded only when enabled (prob > 0) so
    # checkpoints created before this option stay resumable.
    editing_degrade = transfusion_cfg.get("editing_degrade")
    if editing_degrade and float(editing_degrade.get("prob", 0) or 0) > 0:
        signature["editing_degrade"] = _normalize_resume_value(editing_degrade)
    # Interleaved stream options: recorded only when configured so older
    # checkpoints without them stay resumable.
    for key in (
        "interleaved_diff_loss_weight",
        "interleaved_min_pixels",
        "interleaved_max_pixels",
    ):
        if transfusion_cfg.get(key) is not None:
            signature[key] = _normalize_resume_value(transfusion_cfg[key])

    stream_paths: Dict[str, Any] = {}
    data_streams = transfusion_cfg.get("data_streams") or {}
    if isinstance(data_streams, dict):
        stream_paths.update(data_streams)
    train_data_path = transfusion_cfg.get("train_data_path")
    if isinstance(train_data_path, (list, tuple)):
        stream_paths.update(
            {f"train_data_path[{index}]": value for index, value in enumerate(train_data_path)}
        )
    elif train_data_path:
        stream_paths["train_data_path"] = train_data_path

    stream_hashes = {}
    for name, path_value in stream_paths.items():
        path = Path(str(path_value)).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        if path.is_file():
            try:
                parsed = yaml.safe_load(path.read_text())
                canonical = yaml.safe_dump(parsed, sort_keys=True).encode("utf-8")
            except (OSError, UnicodeError, yaml.YAMLError) as exc:
                raise RuntimeError(
                    f"Cannot fingerprint data configuration {path}: {exc}"
                ) from exc
            stream_hashes[str(name)] = hashlib.sha256(canonical).hexdigest()
    signature["data_config_sha256"] = stream_hashes
    return signature


def _load_tracker_step(checkpoint_root: Path) -> int | None:
    """Read the same checkpoint trackers that Megatron Bridge prioritizes."""
    bridge_tracker = checkpoint_root / "latest_train_state.pt"
    bridge_step = None
    if bridge_tracker.is_file():
        try:
            state = torch.load(bridge_tracker, map_location="cpu", weights_only=False)
            bridge_step = int(state["step"])
        except Exception as exc:
            raise RuntimeError(
                f"Cannot read checkpoint tracker {bridge_tracker}: {exc}"
            ) from exc

    legacy_tracker = checkpoint_root / "latest_checkpointed_iteration.txt"
    if legacy_tracker.is_file():
        try:
            legacy_step = int(legacy_tracker.read_text().strip())
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot read checkpoint tracker {legacy_tracker}: {exc}"
            ) from exc
        if bridge_step is not None and bridge_step != legacy_step:
            logger.warning(
                "Checkpoint legacy tracker differs from the authoritative "
                "Bridge tracker: latest_train_state.pt=%d, "
                "latest_checkpointed_iteration.txt=%d; using Bridge tracker",
                bridge_step,
                legacy_step,
            )
            return bridge_step
        return bridge_step if bridge_step is not None else legacy_step
    return bridge_step


def _validate_checkpoint_iteration(checkpoint_root: Path, step: int) -> Path:
    """Reject trackers that point at an incomplete torch_dist checkpoint."""
    iteration_dir = checkpoint_root / f"iter_{step:07d}"
    # Bridge versions differ on whether train_state is embedded in common.pt
    # or written as a standalone file.  The tracker is authoritative, so only
    # require files that identify a complete torch_dist payload in both layouts.
    required = (".metadata", "common.pt", "run_config.yaml")
    missing = [name for name in required if not (iteration_dir / name).is_file()]
    if missing:
        raise RuntimeError(
            f"Checkpoint tracker resolves to an incomplete checkpoint: {iteration_dir}; "
            f"missing={missing}"
        )
    if not any(iteration_dir.glob("*.distcp")):
        raise RuntimeError(
            f"Checkpoint contains no distributed weight shards: {iteration_dir}"
        )
    return iteration_dir


def _load_checkpoint_run_config(iteration_dir: Path) -> Dict[str, Any]:
    """Read one Bridge checkpoint config with consistent error handling."""
    run_config = iteration_dir / "run_config.yaml"
    try:
        with run_config.open("r") as stream:
            payload = yaml.safe_load(stream) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Cannot read checkpoint model config {run_config}: {exc}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"Checkpoint config must be a mapping: {run_config}")
    return payload


def _validate_checkpoint_model_kind(iteration_dir: Path) -> None:
    """Reject a mixture-of-experts base checkpoint before model-weight loading."""
    payload = _load_checkpoint_run_config(iteration_dir)
    run_config = iteration_dir / "run_config.yaml"

    model_config = payload.get("model") or {}
    checkpoint_num_experts = model_config.get("num_moe_experts")
    if checkpoint_num_experts is None:
        return
    try:
        checkpoint_is_moe = int(checkpoint_num_experts) > 1
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Invalid model.num_moe_experts={checkpoint_num_experts!r} in {run_config}"
        ) from exc
    if checkpoint_is_moe:
        raise ValueError(
            f"{iteration_dir} contains a mixture-of-experts checkpoint; only the "
            "dense Qwen3-VL backbone is supported"
        )


def _validate_pretrained_model_architecture(
    iteration_dir: Path,
    model_cfg: Any,
) -> None:
    """Validate base-model shapes while allowing TP/EP resharding."""
    payload = _load_checkpoint_run_config(iteration_dir)
    saved_model = payload.get("model") or {}
    architecture_fields = (
        "num_layers",
        "hidden_size",
        "ffn_hidden_size",
        "moe_ffn_hidden_size",
        "num_attention_heads",
        "num_query_groups",
        "head_dim",
        "vocab_size",
        "num_moe_experts",
        "moe_router_topk",
        "decoder_sparse_step",
        "mlp_only_layers",
    )
    mismatches = []
    for field in architecture_fields:
        if field not in saved_model or not hasattr(model_cfg, field):
            continue
        saved_value = _normalize_resume_value(saved_model[field])
        current_value = _normalize_resume_value(getattr(model_cfg, field))
        if saved_value != current_value:
            mismatches.append(
                f"model.{field}: checkpoint={saved_value!r}, current={current_value!r}"
            )

    saved_vision = saved_model.get("vision_config") or {}
    current_vision = getattr(model_cfg, "vision_config", None)
    if isinstance(saved_vision, dict) and current_vision is not None:
        for field in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_heads",
            "patch_size",
            "spatial_merge_size",
            "temporal_patch_size",
            "in_channels",
        ):
            if field not in saved_vision or not hasattr(current_vision, field):
                continue
            saved_value = _normalize_resume_value(saved_vision[field])
            current_value = _normalize_resume_value(getattr(current_vision, field))
            if saved_value != current_value:
                mismatches.append(
                    f"model.vision_config.{field}: checkpoint={saved_value!r}, "
                    f"current={current_value!r}"
                )

    if mismatches:
        raise ValueError(
            "Pretrained checkpoint architecture does not match hf_path:\n  - "
            + "\n  - ".join(mismatches[:30])
        )


def _normalize_resume_value(value: Any) -> Any:
    """Convert config values to stable plain-Python values for comparison."""
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_normalize_resume_value(item) for item in value]
    if isinstance(value, list):
        return [_normalize_resume_value(item) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _normalize_resume_value(item)
            for key, item in value.items()
        }
    return value


def _validate_exact_resume_config(
    iteration_dir: Path,
    config: ConfigContainer,
) -> None:
    """Reject structural/configuration drift during an in-place exact resume."""
    payload = _load_checkpoint_run_config(iteration_dir)
    comparisons = (
        (
            "model",
            config.model,
            (
                "num_layers",
                "hidden_size",
                "ffn_hidden_size",
                "moe_ffn_hidden_size",
                "num_attention_heads",
                "num_query_groups",
                "head_dim",
                "vocab_size",
                "num_moe_experts",
                "moe_router_topk",
                "decoder_sparse_step",
                "mlp_only_layers",
                "tensor_model_parallel_size",
                "pipeline_model_parallel_size",
                "context_parallel_size",
                "expert_model_parallel_size",
                "expert_tensor_parallel_size",
                "freeze_language_model",
                "freeze_vision_model",
                "freeze_vision_projection",
                "AdLN_dim",
                "diffusion_head_low_layers",
                "diffusion_head_high_layers",
                "diffusion_head_high_post_layers",
                "diffusion_head_qk_norm",
                "hi_gate_drop_prob",
                "freeze_diffusion_head_high_last_3_layers_and_b",
                "train_only_hi_gate_and_diffusion_head_high",
                "freeze_hi_gate",
                "freeze_cheers_time_embeddings",
                "predict_x0",
                "transfusion_training_signature",
            ),
        ),
        (
            "dataset",
            config.dataset,
            (
                "seq_length",
                "global_batch_size",
                "micro_batch_size",
                "num_workers",
                "packing_buffer_size",
                "schedule",
                "streams",
                "batch_schedule_strict",
            ),
        ),
        (
            "ddp",
            config.ddp,
            (
                "data_parallel_sharding_strategy",
                "use_distributed_optimizer",
                "use_megatron_fsdp",
            ),
        ),
        (
            "rng",
            config.rng,
            ("seed",),
        ),
    )

    mismatches = []
    for section_name, current_section, fields in comparisons:
        saved_section = payload.get(section_name) or {}
        if not isinstance(saved_section, dict):
            mismatches.append(
                f"{section_name}=invalid checkpoint section {type(saved_section).__name__}"
            )
            continue
        for field in fields:
            # Older checkpoints may predate a non-structural field.  Shape/key
            # compatibility is still enforced by distributed checkpoint load.
            if not hasattr(current_section, field):
                continue
            if field in saved_section:
                saved_raw_value = saved_section[field]
            elif section_name == "model" and field == "diffusion_head_high_post_layers":
                # Checkpoints created before this option used the original path.
                saved_raw_value = 0
            elif section_name == "model" and field == "diffusion_head_qk_norm":
                # Checkpoints created before this option had no DiT QK-norm.
                saved_raw_value = False
            else:
                continue
            saved_value = _normalize_resume_value(saved_raw_value)
            current_value = _normalize_resume_value(getattr(current_section, field))
            if saved_value != current_value:
                mismatches.append(
                    f"{section_name}.{field}: checkpoint={saved_value!r}, "
                    f"current={current_value!r}"
                )

    saved_dataset = payload.get("dataset") or {}
    if (
        isinstance(saved_dataset, dict)
        and "shuffle_buffer_size" in saved_dataset
        and hasattr(config.dataset, "shuffle_buffer_size")
    ):
        saved_shuffle_size = _normalize_resume_value(
            saved_dataset["shuffle_buffer_size"]
        )
        current_shuffle_size = _normalize_resume_value(
            config.dataset.shuffle_buffer_size
        )
        if saved_shuffle_size != current_shuffle_size:
            logger.warning(
                "shuffle_buffer_size changed during exact resume: checkpoint=%r, "
                "current=%r. Energon can restore the saved buffer/RNG state, "
                "but sample order after the resume point will differ.",
                saved_shuffle_size,
                current_shuffle_size,
            )

    if mismatches:
        raise ValueError(
            "Exact in-place resume configuration changed:\n  - "
            + "\n  - ".join(mismatches[:30])
            + "\nStart a new checkpoint.save directory for a branched run instead."
        )


def _validate_checkpoint_optimizer_state(iteration_dir: Path) -> None:
    """Validate optimizer-saving metadata without deserializing ``common.pt``.

    In ``torch_dist`` checkpoints the optimizer is sharded into ``*.distcp``;
    ``common.pt`` normally contains only small metadata (not ``optimizer`` keys).
    The old implementation loaded the entire file and then incorrectly rejected
    valid checkpoints whose optimizer was correctly stored in the shards.  The
    distributed loader remains the source of truth for the actual state.
    """
    common_file = iteration_dir / "common.pt"
    if not common_file.is_file():
        raise RuntimeError(
            f"Checkpoint {iteration_dir} cannot provide exact optimizer resume; "
            f"common.pt is missing. Use it only as pretrained_checkpoint."
        )
    payload = _load_checkpoint_run_config(iteration_dir)
    checkpoint_cfg = payload.get("checkpoint") or {}
    if checkpoint_cfg.get("save_optim") is False:
        raise RuntimeError(
            f"Checkpoint {iteration_dir} was saved with checkpoint.save_optim=false; "
            "use it only as pretrained_checkpoint or set finetune=true."
        )


def _same_path(left: str | None, right: str | None) -> bool:
    if not left or not right:
        return False
    return Path(left).expanduser().resolve() == Path(right).expanduser().resolve()


def _launcher_rank() -> int:
    """Global rank as reported by the launcher, before torch.distributed exists.

    Startup validation runs in ``main()`` ahead of ``init_process_group``, so
    ``torch.distributed.get_rank()`` is unavailable here.
    """
    for variable in ("RANK", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID"):
        raw = os.environ.get(variable)
        if raw is None:
            continue
        try:
            return int(raw)
        except ValueError:
            continue
    return 0


def _validate_runtime_config(
    config: ConfigContainer,
    transfusion_cfg: Dict[str, Any],
) -> None:
    """Fail early on configurations that cannot provide a safe exact resume."""
    native_max_pixels = transfusion_cfg.get("gen_max_native_pixels")
    if native_max_pixels is not None and int(native_max_pixels) <= 0:
        raise ValueError("gen_max_native_pixels must be positive when configured")

    model_cfg = config.model
    if not isinstance(model_cfg, TransfusionQwen3VLProvider):
        raise TypeError(
            f"Unexpected Transfusion model provider: {type(model_cfg).__name__}"
        )

    if (
        bool(model_cfg.train_only_hi_gate_and_diffusion_head_high)
        and bool(model_cfg.freeze_diffusion_head_high_last_3_layers_and_b)
    ):
        raise ValueError(
            "model.train_only_hi_gate_and_diffusion_head_high cannot be combined "
            "with model.freeze_diffusion_head_high_last_3_layers_and_b"
        )

    if (
        bool(model_cfg.train_only_hi_gate_and_diffusion_head_high)
        and bool(model_cfg.freeze_hi_gate)
    ):
        raise ValueError(
            "model.train_only_hi_gate_and_diffusion_head_high cannot be combined "
            "with model.freeze_hi_gate: the former trains cheers_hi_gate, the "
            "latter freezes it"
        )

    post_layers = model_cfg.diffusion_head_high_post_layers
    if (
        isinstance(post_layers, bool)
        or not isinstance(post_layers, int)
        or post_layers < 0
    ):
        raise ValueError(
            "model.diffusion_head_high_post_layers must be a non-negative integer, "
            f"got {post_layers!r}"
        )

    qk_norm = model_cfg.diffusion_head_qk_norm
    if not isinstance(qk_norm, bool):
        raise ValueError(
            "model.diffusion_head_qk_norm must be a boolean, "
            f"got {qk_norm!r}"
        )

    hi_gate_drop_prob = model_cfg.hi_gate_drop_prob
    if (
        isinstance(hi_gate_drop_prob, bool)
        or not isinstance(hi_gate_drop_prob, (int, float))
        or not 0.0 <= float(hi_gate_drop_prob) < 1.0
    ):
        raise ValueError(
            "model.hi_gate_drop_prob must be a float in [0, 1), got "
            f"{hi_gate_drop_prob!r}"
        )
    if float(hi_gate_drop_prob) > 0.0 and model_cfg.train_only_hi_gate_and_diffusion_head_high:
        raise ValueError(
            "model.hi_gate_drop_prob > 0 is pointless with "
            "model.train_only_hi_gate_and_diffusion_head_high: dropping the "
            "high-resolution residual is meant to push signal into "
            "diffusion_head_low and the LLM, but both are frozen in that stage."
        )

    tp = int(model_cfg.tensor_model_parallel_size)
    pp = int(model_cfg.pipeline_model_parallel_size)
    cp = int(model_cfg.context_parallel_size)
    if min(tp, pp, cp) < 1:
        raise ValueError(f"TP/PP/CP must be positive, got TP={tp}, PP={pp}, CP={cp}")
    if pp != 1:
        raise ValueError(
            "Transfusion image generation currently requires pipeline_model_parallel_size=1; "
            "ViT and diffusion-head activations are not transferred across PP stages."
        )
    if cp != 1:
        raise ValueError(
            "Transfusion image masks and diffusion heads currently require "
            "context_parallel_size=1."
        )
    if getattr(model_cfg, "virtual_pipeline_model_parallel_size", None) is not None:
        raise ValueError("Virtual pipeline parallelism is not supported by Transfusion training")

    vision_cfg = model_cfg.vision_config
    tp_dimensions = {
        "model.hidden_size": int(model_cfg.hidden_size),
        "model.num_attention_heads": int(model_cfg.num_attention_heads),
        "model.num_query_groups": int(model_cfg.num_query_groups),
        "model.AdLN_dim": int(model_cfg.AdLN_dim),
        "model.vision_config.hidden_size": int(vision_cfg.hidden_size),
        "model.vision_config.num_heads": int(vision_cfg.num_heads),
    }
    if post_layers > 0:
        post_hidden_size = 3 * 16 * 16
        post_num_heads = int(vision_cfg.num_heads)
        if post_hidden_size % post_num_heads != 0:
            raise ValueError(
                "The 768-dimensional post-projection Transformer is incompatible "
                f"with vision num_heads={post_num_heads}"
            )
        tp_dimensions["diffusion_head_high post hidden_size"] = post_hidden_size
    invalid_tp_dimensions = {
        name: value
        for name, value in tp_dimensions.items()
        if value % tp != 0
    }
    if invalid_tp_dimensions:
        raise ValueError(
            f"TP={tp} cannot shard all Transfusion attention/head dimensions: "
            f"{invalid_tp_dimensions}"
        )

    try:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError as exc:
        raise ValueError(f"Invalid WORLD_SIZE={os.environ.get('WORLD_SIZE')!r}") from exc
    attention_model_parallel = tp * pp * cp
    if world_size % attention_model_parallel != 0:
        raise ValueError(
            f"WORLD_SIZE={world_size} is not divisible by TP*PP*CP="
            f"{attention_model_parallel}"
        )
    attention_dp = world_size // attention_model_parallel

    global_batch_size = int(config.train.global_batch_size)
    micro_batch_size = int(config.train.micro_batch_size)
    if global_batch_size <= 0 or micro_batch_size <= 0:
        raise ValueError(
            "train.global_batch_size and train.micro_batch_size must be positive, "
            f"got global_batch_size={global_batch_size}, micro_batch_size={micro_batch_size}"
        )
    train_iters = int(config.train.train_iters)
    save_interval = config.checkpoint.save_interval
    if train_iters <= 0:
        raise ValueError(f"train.train_iters must be positive, got {train_iters}")
    if save_interval is None or int(save_interval) <= 0:
        raise ValueError(
            "checkpoint.save_interval must be a positive integer for long-running training"
        )
    batch_unit = micro_batch_size * attention_dp
    if global_batch_size % batch_unit != 0:
        raise ValueError(
            f"global_batch_size={global_batch_size} must be divisible by "
            f"micro_batch_size*attention_DP={batch_unit}"
        )
    if int(config.dataset.global_batch_size) != global_batch_size:
        raise ValueError("train.global_batch_size and dataset.global_batch_size must match")
    if int(config.dataset.micro_batch_size) != micro_batch_size:
        raise ValueError("train.micro_batch_size and dataset.micro_batch_size must match")

    schedule = transfusion_cfg.get("batch_schedule")
    streams = transfusion_cfg.get("data_streams")
    if schedule is not None or streams is not None:
        if not isinstance(schedule, dict) or not isinstance(streams, dict):
            raise ValueError("batch_schedule and data_streams must both be configured")
        if not schedule or not streams:
            raise ValueError("batch_schedule and data_streams cannot be empty")
        if set(schedule) != set(streams):
            raise ValueError(
                "batch_schedule and data_streams must have identical keys: "
                f"schedule={sorted(schedule)}, streams={sorted(streams)}"
            )
        invalid_schedule = {
            name: value
            for name, value in schedule.items()
            if isinstance(value, bool) or not isinstance(value, int) or value < 0
        }
        if invalid_schedule:
            raise ValueError(
                "batch_schedule values must be non-negative integers: "
                f"invalid={invalid_schedule}"
            )
        if not any(value > 0 for value in schedule.values()):
            raise ValueError("batch_schedule must enable at least one data stream")
        if sum(schedule.values()) != global_batch_size:
            raise ValueError(
                f"batch_schedule sum={sum(schedule.values())} must equal "
                f"global_batch_size={global_batch_size}"
            )
        indivisible = {
            name: value
            for name, value in schedule.items()
            if value % micro_batch_size != 0
        }
        if indivisible:
            raise ValueError(
                "Each batch_schedule count must be divisible by "
                f"micro_batch_size={micro_batch_size}; invalid={indivisible}"
            )
        if not bool(transfusion_cfg.get("batch_schedule_strict", True)):
            logger.warning(
                "batch_schedule_strict=false permits timeout fallback and can "
                "change the planned per-iteration modality counts. Use true for "
                "the strictest long-run training semantics."
            )

    if transfusion_cfg.get("masked_i2i") and not (schedule or {}).get("masked_i2i"):
        logger.warning(
            "transfusion.masked_i2i is configured but batch_schedule.masked_i2i is "
            "missing or 0; these samples will not be produced."
        )

    checkpoint_cfg = config.checkpoint
    if checkpoint_cfg.ckpt_format != "torch_dist":
        raise ValueError("Transfusion long-run checkpoints require ckpt_format='torch_dist'")
    if checkpoint_cfg.async_save:
        raise ValueError("Use synchronous checkpoint saving for exact Transfusion long-run resume")
    if not checkpoint_cfg.fully_parallel_save:
        raise ValueError("checkpoint.fully_parallel_save must remain enabled")
    if not checkpoint_cfg.dist_ckpt_optim_fully_reshardable:
        raise ValueError("checkpoint.dist_ckpt_optim_fully_reshardable must remain enabled")
    if (
        (checkpoint_cfg.load or checkpoint_cfg.pretrained_checkpoint)
        and not checkpoint_cfg.fully_parallel_load
    ):
        # The checkpoint is written with fully-parallel sharding.  Loading it
        # through the ordinary strategy makes every DP rank read the same
        # shards from shared storage, which is especially expensive on GPFS.
        # This is a read-side optimization and does not change checkpoint state.
        logger.info(
            "Enabling checkpoint.fully_parallel_load for distributed checkpoint "
            "restore to avoid duplicate shared-filesystem reads"
        )
        checkpoint_cfg.fully_parallel_load = True
    if checkpoint_cfg.save is None:
        raise ValueError("checkpoint.save is required")
    if not checkpoint_cfg.save_optim or not checkpoint_cfg.save_rng:
        raise ValueError(
            "Exact long-run resume requires checkpoint.save_optim=true and save_rng=true"
        )

    dataloader_save = getattr(config.dataset, "dataloader_save", None)
    if not _same_path(dataloader_save, checkpoint_cfg.save):
        raise ValueError(
            "Exact long-run resume requires dataset.dataloader_save to equal "
            "checkpoint.save from the first training step"
        )
    # Checkpoint inspection below is read-only and returns the same verdict on
    # every rank.  Repeating the large iter_* directory listings and repeated
    # run_config.yaml reads on all ranks turns startup into a shared-filesystem
    # metadata storm whose rank skew is absorbed by the first collective, which
    # then trips distributed_timeout_minutes.  Only the checks that feed control
    # flow or mutate the config stay on every rank; the pure guardrails run on
    # rank 0, whose failure aborts the whole job through the launcher.
    is_validation_rank = _launcher_rank() == 0
    load_path = checkpoint_cfg.load
    save_path = checkpoint_cfg.save
    load_step = None
    if load_path:
        load_root = Path(load_path).expanduser()
        tracker_step = _load_tracker_step(load_root) if load_root.is_dir() else None
        if checkpoint_cfg.ckpt_step is not None:
            load_step = int(checkpoint_cfg.ckpt_step)
        else:
            load_step = tracker_step
        if is_validation_rank:
            if load_step is not None:
                _validate_checkpoint_iteration(load_root, load_step)
            elif load_root.is_dir() and any(load_root.glob("iter_*")):
                raise RuntimeError(
                    f"Checkpoint directory has iter_* data but no valid tracker: {load_root}"
                )

    same_run = _same_path(load_path, save_path)
    if not same_run:
        logger.warning(
            "checkpoint.load and checkpoint.save differ; this is a branched/stage "
            "transition, not an exact in-place resume. Long-run restarts must point "
            "load back to the same save directory."
        )
        if load_step is not None and (
            checkpoint_cfg.finetune or not checkpoint_cfg.load_optim
        ):
            logger.warning(
                "This checkpoint load is configured as finetuning: "
                "finetune=%s load_optim=%s. Model weights are loaded, but the "
                "optimizer/scheduler state and iteration counter are intentionally "
                "reset; this is not a bitwise continuation.",
                checkpoint_cfg.finetune,
                checkpoint_cfg.load_optim,
            )
    if same_run and checkpoint_cfg.ckpt_step is not None:
        raise ValueError(
            "checkpoint.ckpt_step must be unset when checkpoint.load equals checkpoint.save; "
            "otherwise every restart reloads that fixed old step instead of the latest checkpoint."
        )
    if same_run and load_step is not None:
        if checkpoint_cfg.finetune:
            raise ValueError("checkpoint.finetune must be false for an exact in-place resume")
        if not checkpoint_cfg.load_optim:
            raise ValueError(
                "Exact resume requires checkpoint.load_optim=true"
            )
        dataloader_files = list(
            (Path(save_path) / f"iter_{load_step:07d}").glob(
                "train_dataloader_dprank*.pt"
            )
        )
        saved_dataloader_dp = len(dataloader_files)
        resume_mode = str(
            transfusion_cfg.get(
                "dataloader_resume_mode",
                getattr(config.dataset, "dataloader_resume_mode", "exact"),
            )
        )
        dataloader_topology_changed = saved_dataloader_dp != attention_dp
        if dataloader_topology_changed:
            message = (
                "Checkpoint dataloader topology changed or is incomplete: "
                f"found {saved_dataloader_dp} DP state files, expected {attention_dp}"
            )
            if resume_mode == "exact":
                raise RuntimeError(
                    message
                    + "; exact Energon state resharding is unsupported"
                )
            # Model/optimizer distributed checkpoints can be resharded across
            # DP ranks, but Energon's per-rank source offsets cannot.  The
            # provider will therefore start a fresh data stream on the new
            # topology while preserving model, optimizer, scheduler, and step.
            logger.warning(
                "%s; dataloader_resume_mode=%s will start fresh data state "
                "while preserving model/optimizer progress",
                message,
                resume_mode,
            )
            # RNG state is also replicated by DP rank in torch_dist
            # checkpoints.  New DP ranks cannot restore the old rank-indexed
            # RNG shards, and the data stream is fresh anyway, so skip RNG
            # loading for this one restore.  Keep checkpoint.load_rng=true in
            # the persistent config so subsequent checkpoints remain normally
            # resumable on the new topology.
            if checkpoint_cfg.load_rng:
                setattr(config, "_skip_rng_on_resume", True)
                logger.warning(
                    "Skipping checkpoint RNG restore for the changed DP "
                    "topology; RNG state will be initialized from the current run"
                )
        elif not checkpoint_cfg.load_rng:
            raise ValueError(
                "Exact resume requires checkpoint.load_optim=true and load_rng=true"
            )
        if checkpoint_cfg.load_optim and is_validation_rank:
            _validate_checkpoint_optimizer_state(
                Path(save_path) / f"iter_{load_step:07d}"
            )
        if is_validation_rank:
            _validate_exact_resume_config(
                Path(save_path) / f"iter_{load_step:07d}",
                config,
            )
            uncommitted_iterations = []
            for candidate in Path(save_path).glob("iter_*"):
                try:
                    candidate_step = int(candidate.name.removeprefix("iter_"))
                except ValueError:
                    continue
                if candidate_step > load_step:
                    uncommitted_iterations.append(candidate)
            if uncommitted_iterations:
                raise RuntimeError(
                    "Checkpoint directory contains iterations newer than the "
                    f"authoritative tracker step {load_step}; these are uncommitted "
                    "remnants from an interrupted save and will collide with a future "
                    f"save: {[str(path) for path in sorted(uncommitted_iterations)[:10]]}"
                )

    if is_validation_rank and not same_run and load_step is not None:
        source_iteration = load_root / f"iter_{load_step:07d}"
        source_payload = _load_checkpoint_run_config(source_iteration)
        source_model = source_payload.get("model") or {}
        source_post_layers = source_model.get(
            "diffusion_head_high_post_layers", 0
        )
        if source_post_layers != post_layers and not checkpoint_cfg.finetune:
            raise ValueError(
                "Changing diffusion_head_high_post_layers changes the optimizer "
                "parameter set. Start the branched run with a new checkpoint.save "
                "and dataset.dataloader_save directory and checkpoint.finetune=true. "
                f"Source layers={source_post_layers}, current layers={post_layers}."
            )
        source_qk_norm = bool(source_model.get("diffusion_head_qk_norm", False))
        if source_qk_norm != qk_norm and not checkpoint_cfg.finetune:
            raise ValueError(
                "Changing diffusion_head_qk_norm adds or removes DiT q_norm/k_norm "
                "parameters and changes the optimizer parameter set. Start the "
                "branched run with a new checkpoint.save and dataset.dataloader_save "
                "directory and checkpoint.finetune=true. "
                f"Source qk_norm={source_qk_norm}, current qk_norm={qk_norm}."
            )

    if load_step is None and checkpoint_cfg.pretrained_checkpoint:
        pretrained_path = checkpoint_cfg.pretrained_checkpoint
        pretrained_root = Path(pretrained_path).expanduser()
        pretrained_step = _load_tracker_step(pretrained_root)
        if pretrained_step is None:
            raise RuntimeError(
                f"No valid checkpoint tracker found in pretrained checkpoint: {pretrained_root}"
            )
        if is_validation_rank:
            pretrained_iteration = _validate_checkpoint_iteration(pretrained_root, pretrained_step)
            _validate_checkpoint_model_kind(pretrained_iteration)
            _validate_pretrained_model_architecture(
                pretrained_iteration,
                model_cfg,
            )

    logger.info(
        "Validated training topology: provider=%s world=%d TP=%d PP=%d CP=%d DP=%d",
        type(model_cfg).__name__,
        world_size,
        tp,
        pp,
        cp,
        attention_dp,
    )


def parse_args() -> Tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="Pretrain Transfusion Model with YAML configuration",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default=str(DEFAULT_CONFIG_FILE),
        help=f"Path to YAML config file. Default: {DEFAULT_CONFIG_FILE}",
    )
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args, cli_overrides = parser.parse_known_args()
    return args, cli_overrides


def main() -> None:
    # Exact Transfusion resume intentionally uses synchronous checkpointing
    # (validated below), so do not eagerly create the multiprocessing Manager
    # used only by the async filesystem writer.  On GPFS this otherwise adds a
    # needless process and IPC setup cost to every restart.

    args, cli_overrides = parse_args()

    # ==========================================
    # 步骤 1: 预加载 YAML，提取 transfusion 专属配置
    # ==========================================
    yaml_conf = OmegaConf.create({})
    if args.config_file:
        config_file_path = Path(args.config_file)
        if not config_file_path.exists():
            logger.error("Config file not found: %s", config_file_path)
            sys.exit(1)
        yaml_conf = OmegaConf.load(config_file_path)
    # Apply CLI overrides to the YAML before the first recipe build, so that
    # e.g. `transfusion.hf_path=...` on the command line is honoured even when
    # the path written in the YAML does not exist on this machine.
    preview_conf = _preview_with_cli_overrides(yaml_conf, cli_overrides)
    initial_transfusion_cfg = _extract_recipe_kwargs(preview_conf)

    # ==========================================
    # 步骤 2: 创建基础配置，直接传入 transfusion 参数
    # ==========================================
    recipe_cfg, forward_step_cfg = _split_forward_step_kwargs(
        initial_transfusion_cfg
    )
    recipe_fn = qwen3_vl_4b_finetune_config
    config: ConfigContainer = recipe_fn(**recipe_cfg)

    omega_conf, excluded_fields = create_omegaconf_dict_config(config)

    # ==========================================
    # 步骤 3: 合并 YAML 与 CLI 覆盖参数（标准 Megatron Bridge 字段）
    # ==========================================
    if args.config_file:
        omega_conf = OmegaConf.merge(omega_conf, yaml_conf)

    if cli_overrides:
        omega_conf = parse_hydra_overrides(omega_conf, cli_overrides)

    # Custom Transfusion fields are not members of ConfigContainer and are
    # removed before apply_overrides(). Read their effective values after CLI
    # parsing so command-line overrides are not silently discarded.
    effective_transfusion_cfg = _extract_recipe_kwargs(omega_conf)
    effective_recipe_cfg, forward_step_cfg = _split_forward_step_kwargs(
        effective_transfusion_cfg
    )

    # Custom fields are consumed while constructing the recipe. If a CLI
    # override changed one of them, rebuild once before applying standard fields.
    if effective_recipe_cfg != recipe_cfg:
        config = recipe_fn(**effective_recipe_cfg)
        omega_conf, excluded_fields = create_omegaconf_dict_config(config)
        if args.config_file:
            omega_conf = OmegaConf.merge(omega_conf, yaml_conf)
        if cli_overrides:
            omega_conf = parse_hydra_overrides(omega_conf, cli_overrides)
        effective_transfusion_cfg = _extract_recipe_kwargs(omega_conf)
        effective_recipe_cfg, forward_step_cfg = _split_forward_step_kwargs(
            effective_transfusion_cfg
        )

    scheduler_config = OmegaConf.to_container(
        omega_conf.get("scheduler_config", OmegaConf.create({})), resolve=True
    )

    final_config_dict = OmegaConf.to_container(omega_conf, resolve=True)
    final_config_dict.pop("transfusion", None)  # 已在步骤2处理，移除避免 warning
    final_config_dict.pop("scheduler_config", None)
    apply_overrides(config, final_config_dict, excluded_fields)

    # NullTokenizer is only a Bridge placeholder; keep its advertised size in
    # sync with the actual HF model so startup logs and vocab checks are exact.
    if config.tokenizer.tokenizer_type == "NullTokenizer":
        config.tokenizer.vocab_size = int(config.model.vocab_size)

    config.model.transfusion_training_signature = _build_training_signature(
        effective_transfusion_cfg,
        scheduler_config,
    )

    _validate_runtime_config(
        config=config,
        transfusion_cfg=effective_transfusion_cfg,
    )

    # ==========================================
    # 步骤 4: 核心注入
    # ==========================================
    if hasattr(config, "data") and hasattr(config.data, "task_encoder_cls"):
        config.data.task_encoder_cls = TransfusionTaskEncoder

    # ==========================================
    # 步骤 5: 点火发射
    # ==========================================
    logger.info("启动 Transfusion 预训练主循环...")

    def _aux_i2i_loss_weight(name: str) -> float:
        # I2I 辅助任务 loss 权重默认与 T2I diff_loss_weight 一致
        value = (effective_transfusion_cfg.get(name) or {}).get("diff_loss_weight")
        return float(value if value is not None else forward_step_cfg.get("diff_loss_weight", 1.0))

    forward_step_instance = TransfusionForwardStep(
        scheduler_config=scheduler_config,
        predict_x0=effective_transfusion_cfg.get("predict_x0", False),
        log_per_loss_grad_norm=effective_transfusion_cfg.get(
            "log_per_loss_grad_norm", False
        ),
        grad_norm_interval=effective_transfusion_cfg.get("grad_norm_interval", 100),
        edit_diff_loss_weight=effective_transfusion_cfg.get(
            "edit_diff_loss_weight", 1.0
        ),
        interleaved_diff_loss_weight=effective_transfusion_cfg.get(
            "interleaved_diff_loss_weight", 1.0
        ),
        masked_i2i_diff_loss_weight=_aux_i2i_loss_weight("masked_i2i"),
        diff_loss_weight=forward_step_cfg.get("diff_loss_weight", 1.0),
        hi_gate_monitor_enabled=forward_step_cfg.get("hi_gate_monitor_enabled", False),
        hi_gate_monitor_step=forward_step_cfg.get("hi_gate_monitor_step", 1000),
        hi_gate_monitor_output_dir=(
            forward_step_cfg.get("hi_gate_monitor_output_dir")
            or str(Path(config.checkpoint.save) / "hi_gate_monitor")
        ),
        batch_schedule=effective_transfusion_cfg.get("batch_schedule"),
        seed=int(config.rng.seed),
    )
    pretrain(
        config=config,
        forward_step_func=forward_step_instance
    )


if __name__ == "__main__":
    main()
