# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import dataclasses
from typing import Dict, List, Optional, Union

import torch
from transformers import AutoTokenizer, Qwen2VLImageProcessor
from typing_extensions import TypedDict, Unpack

from megatron.bridge import AutoBridge
from megatron.bridge.data.energon.energon_provider import EnergonProvider
from megatron.bridge.recipes.utils.optimizer_utils import distributed_fused_adam_with_cosine_annealing
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import (
    CheckpointConfig,
    ConfigContainer,
    DistributedDataParallelConfig,
    LoggerConfig,
    RNGConfig,
    TokenizerConfig,
    TrainingConfig,
)
from megatron.bridge.training.mixed_precision import MixedPrecisionConfig

from data.transfusion.transfusion_task_encoder import TransfusionTaskEncoder
from model.transfusion.transfusion_qwen3vl_provider import TransfusionQwen3VLProvider


class Qwen3VLCommonKwargs(TypedDict, total=False):
    """Typed options accepted by Qwen3-VL recipe helper functions."""

    # Core identifiers
    hf_path: str
    dir: Optional[str]
    name: str
    # Dataset configuration
    train_data_path: Optional[List[str]]
    dataset_type: Optional[str]
    tokenizer_model: Optional[str]
    # Model configuration
    tensor_parallelism: int
    pipeline_parallelism: int
    pipeline_parallelism_dtype: Optional[torch.dtype]
    virtual_pipeline_parallelism: Optional[int]
    context_parallelism: int
    sequence_parallelism: bool
    use_megatron_fsdp: bool
    # Training hyperparameters
    train_iters: int
    global_batch_size: int
    micro_batch_size: int
    seq_length: int
    lr: float
    min_lr: float
    lr_warmup_iters: int
    lr_decay_iters: Optional[int]
    eval_interval: int
    save_interval: int
    # Precision / overlap configs
    precision_config: Optional[Union[MixedPrecisionConfig, str]]
    comm_overlap_config: Optional[CommOverlapConfig]
    # Freeze options
    freeze_language_model: bool
    freeze_vision_model: bool
    freeze_vision_projection: bool
    # Vision pixel range (per task type)
    gen_min_pixels: Optional[int]
    gen_max_pixels: Optional[int]
    gen_max_native_pixels: Optional[int]
    und_min_pixels: Optional[int]
    und_max_pixels: Optional[int]
    interleaved_min_pixels: Optional[int]
    interleaved_max_pixels: Optional[int]
    # Cheers DiT head
    AdLN_dim: int
    diffusion_head_recompute: bool
    diffusion_head_low_layers: int
    diffusion_head_high_layers: int
    diffusion_head_high_post_layers: int
    hi_gate_drop_prob: float
    hi_gate_high_info_layer: int
    # Checkpoint options
    pretrained_checkpoint: Optional[str]
    dataloader_save: Optional[str]
    dataloader_resume_mode: str
    # DDP options
    check_for_nan_in_grad: bool
    grad_reduce_in_fp32: bool
    overlap_grad_reduce: bool
    overlap_param_gather: bool
    data_parallel_sharding_strategy: str
    # TransfusionForwardStep options (consumed by pretrain entry, passed here to avoid error)
    predict_x0: bool
    log_per_loss_grad_norm: bool
    grad_norm_interval: int
    edit_diff_loss_weight: float
    interleaved_diff_loss_weight: float
    # CFG (Classifier-Free Guidance) drop rates
    cfg_drop_rate: float
    editing_cfg_drop_rate: float
    enable_generation_instruction: bool
    # Batch schedule (round-robin)
    batch_schedule: Optional[Dict[str, int]]
    batch_schedule_strict: bool
    # Multi-stream
    data_streams: Optional[Dict[str, str]]
    dataloader_timeout_seconds: Optional[float]
    # ViT separate learning rate
    vision_lr: Optional[float]
    vision_min_lr: Optional[float]
    # Masked I2I stream options
    masked_i2i: Optional[Dict]
    editing_drop_trailing_clean_copy: bool
    editing_degrade: Optional[Dict]


def qwen3_vl_4b_finetune_config(**user_kwargs: Unpack[Qwen3VLCommonKwargs]) -> ConfigContainer:
    """Return the base training config for the dense Qwen3-VL-4B-Instruct backbone."""
    recommended_kwargs: Qwen3VLCommonKwargs = {
        "hf_path": "Qwen/Qwen3-VL-4B-Instruct",
        "tensor_parallelism": 1,
        "pipeline_parallelism": 1,
        "freeze_language_model": True,
        "freeze_vision_model": True,
        "freeze_vision_projection": False,
        "min_lr": 1e-6,
        "lr": 1e-5,
        "lr_warmup_iters": 200,
        "micro_batch_size": 1,
        "global_batch_size": 32,
    }
    combined_kwargs: Qwen3VLCommonKwargs = {**recommended_kwargs, **user_kwargs}
    return _transfusion_qwen3_vl_common(**combined_kwargs)


def _transfusion_qwen3_vl_common(
    hf_path: str,
    dir: Optional[str] = None,
    name: str = "qwen3_vl_finetune",
    pretrained_checkpoint: Optional[str] = None,
    # Dataset configuration
    train_data_path: Optional[List[str]] = None,
    dataset_type: Optional[str] = None,
    tokenizer_model: Optional[str] = None,
    num_workers: int = 2,
    packing_buffer_size: Optional[int] = None,
    shuffle_buffer_size: int = 100,
    dataloader_save: Optional[str] = None,
    dataloader_resume_mode: str = "exact",
    # Model configuration
    tensor_parallelism: int = 2,
    pipeline_parallelism: int = 1,
    pipeline_parallelism_dtype: Optional[torch.dtype] = None,
    virtual_pipeline_parallelism: Optional[int] = None,
    context_parallelism: int = 1,
    sequence_parallelism: bool = False,
    use_megatron_fsdp: bool = False,
    # Training hyperparameters
    train_iters: int = 300000,
    global_batch_size: int = 32,
    micro_batch_size: int = 2,
    seq_length: int = 512,
    lr: float = 3e-4,
    min_lr: float = 3e-5,
    lr_warmup_iters: int = 500,
    lr_decay_iters: Optional[int] = None,
    eval_interval: int = 500,
    save_interval: int = 500,
    # Precision and comm overlap
    precision_config: Optional[Union[MixedPrecisionConfig, str]] = "bf16_mixed",
    comm_overlap_config: Optional[CommOverlapConfig] = None,
    # Freeze options
    freeze_language_model: bool = True,
    freeze_vision_model: bool = True,
    freeze_vision_projection: bool = False,
    # Vision pixel range (per task type)
    gen_min_pixels: Optional[int] = None,
    gen_max_pixels: Optional[int] = None,
    gen_max_native_pixels: Optional[int] = None,
    und_min_pixels: Optional[int] = None,
    und_max_pixels: Optional[int] = None,
    # 图文交错生成像素范围，未设置时沿用 gen_min_pixels / gen_max_pixels
    interleaved_min_pixels: Optional[int] = None,
    interleaved_max_pixels: Optional[int] = None,
    cfg_drop_rate: float = 0.1,
    editing_cfg_drop_rate: float = 0.0,
    square_crop: bool = False,
    enable_und_bidirection: bool = False,
    enable_think: bool = False,  # 是否在 SFT 训练时注入 <think> 块
    editing_encode_type: str = "cheers",  # cheers 模式固定
    # ViT recompute (gradient checkpointing for vision model)
    vit_recompute: bool = False,
    # Cheers mode: ViT 统一编码器 + pixel 空间扩散
    AdLN_dim: int = 256,
    diffusion_head_recompute: bool = False,
    # 两级 DiT head 层数 (yaml: transfusion.diffusion_head_low_layers / _high_layers)
    diffusion_head_low_layers: int = 4,
    diffusion_head_high_layers: int = 6,
    diffusion_head_high_post_layers: int = 0,
    # 每张图独立 drop HiGate 的高分辨率 ViT residual (yaml: transfusion.hi_gate_drop_prob)
    hi_gate_drop_prob: float = 0.0,
    # HiGate high_info 取自 ViT 的哪一层 (yaml: transfusion.hi_gate_high_info_layer)
    # 0 = patch_embed 输出 (不含 pos_embed)，N = 第 N 个 ViT block 的输出
    hi_gate_high_info_layer: int = 0,
    # DDP options
    check_for_nan_in_grad: bool = True,
    grad_reduce_in_fp32: bool = True,
    overlap_grad_reduce: bool = False,
    overlap_param_gather: bool = False,
    average_in_collective: bool = True,
    data_parallel_sharding_strategy: str = "optim_grads_params",
    use_distributed_optimizer: bool = True,
    # predict_x0 / log_per_loss_grad_norm / grad_norm_interval / edit_diff_loss_weight:
    # handled by pretrain entry (TransfusionForwardStep), accepted here to avoid **kwargs error
    predict_x0: bool = False,
    log_per_loss_grad_norm: bool = False,
    grad_norm_interval: int = 100,
    edit_diff_loss_weight: float = 1.0,
    interleaved_diff_loss_weight: float = 1.0,
    # Batch schedule: 确定性 round-robin 调度，按模态比例出 batch
    batch_schedule: Optional[Dict[str, int]] = None,
    batch_schedule_strict: bool = True,
    # 多流模式: 每个模态独立 pipeline，配合 batch_schedule 使用
    data_streams: Optional[Dict[str, str]] = None,
    # 单个 worker-backed 数据流等待上限；超时由多流 strict/relaxed 策略处理
    dataloader_timeout_seconds: Optional[float] = 300.0,
    # ViT 单独学习率（为 None 时与全局 lr 一致）
    vision_lr: Optional[float] = None,
    vision_min_lr: Optional[float] = None,
    enable_generation_instruction: bool = True,
    # Masked I2I 参数 (data_streams/batch_schedule 中的 masked_i2i 流使用)
    masked_i2i: Optional[Dict] = None,
    # 编辑布局中末尾生成图省掉无后文消费的 clean copy (editing / masked_i2i)
    editing_drop_trailing_clean_copy: bool = False,
    # 编辑样本输入退化增广 (参考图与目标图同步退化), 见 TransfusionTaskEncoder._EDITING_DEGRADE_DEFAULTS
    editing_degrade: Optional[Dict] = None,
) -> ConfigContainer:
    """
    The dataset pipeline is conversation-based. To train multimodal tokens, ensure your
    preprocessed data includes placeholders (e.g., <image>) as needed.
    """
    if dataloader_resume_mode not in {"exact", "drop_pending", "fresh"}:
        raise ValueError(
            "dataloader_resume_mode must be one of 'exact', 'drop_pending', "
            f"or 'fresh'; got {dataloader_resume_mode!r}"
        )

    base_output_dir = dir if dir is not None else os.path.join(os.getcwd(), "nemo_experiments")
    run_output_dir = os.path.join(base_output_dir, name)
    checkpoint_dir = os.path.join(run_output_dir, "checkpoints")
    tensorboard_dir = os.path.join(run_output_dir, "tb_logs")

    bridge = AutoBridge.from_hf_pretrained(hf_path)
    base_model_cfg = bridge.to_megatron_provider(load_weights=False)
    kwargs = {f.name: getattr(base_model_cfg, f.name) for f in dataclasses.fields(base_model_cfg)}
    kwargs.update({
        "tensor_model_parallel_size": tensor_parallelism,
        "pipeline_model_parallel_size": pipeline_parallelism,
        "pipeline_dtype": pipeline_parallelism_dtype,
        "virtual_pipeline_model_parallel_size": virtual_pipeline_parallelism,
        "context_parallel_size": context_parallelism,
        "sequence_parallel": sequence_parallelism,
        "freeze_language_model": freeze_language_model,
        "freeze_vision_model": freeze_vision_model,
        "freeze_vision_projection": freeze_vision_projection,
        "seq_length": seq_length,
        "vit_recompute": vit_recompute,
        "AdLN_dim": AdLN_dim,
        "diffusion_head_recompute": diffusion_head_recompute,
        "diffusion_head_low_layers": diffusion_head_low_layers,
        "diffusion_head_high_layers": diffusion_head_high_layers,
        "diffusion_head_high_post_layers": diffusion_head_high_post_layers,
        "hi_gate_drop_prob": hi_gate_drop_prob,
        "hi_gate_high_info_layer": hi_gate_high_info_layer,
        # Metadata only: the forward step owns target construction, while the
        # provider persists its semantics in run_config.yaml.
        "predict_x0": predict_x0,
    })

    # Only dense Qwen3-VL backbones are supported.
    if getattr(base_model_cfg, "num_moe_experts", None):
        raise ValueError(
            f"hf_path={hf_path!r} is a mixture-of-experts model; this release "
            "supports the dense Qwen3-VL-4B-Instruct backbone only."
        )
    ProviderCls = TransfusionQwen3VLProvider

    # 过滤掉 provider 不认识的字段
    valid_fields = {f.name for f in dataclasses.fields(ProviderCls)}
    kwargs = {k: v for k, v in kwargs.items() if k in valid_fields}
    model_cfg = ProviderCls(**kwargs)

    # TE fused cross-entropy: 避免具现化 (seq_len, vocab/TP) 的巨型 logits 张量，大幅省显存
    model_cfg.cross_entropy_fusion_impl = "te"


    # Optimizer and scheduler
    opt_config, scheduler = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=lr_warmup_iters,
        lr_decay_iters=lr_decay_iters if lr_decay_iters is not None else train_iters,
        max_lr=lr,
        min_lr=min_lr,
    )

    # ==========================================
    # 数据集 Provider 替换
    # ==========================================
    _dataset_choice = dataset_type or "energon"
    _processor_model = tokenizer_model or hf_path

    if _dataset_choice == "energon":
        tokenizer = AutoTokenizer.from_pretrained(_processor_model)
        image_processor = Qwen2VLImageProcessor.from_pretrained(_processor_model)

        # 如果不能满足需求，需要自定义TransfusionEnergonProvider
        def _make_task_encoder(batch_schedule=None, batch_schedule_strict=True, stream_name=None):
            """工厂函数：创建独立的 TaskEncoder 实例（多流模式下每条流一个）。

            stream_name 为 "masked_i2i" 的流把 T2I 样本在线转成 masked I2I 编辑样本。
            """
            return TransfusionTaskEncoder(
                tokenizer=tokenizer,
                image_processor=image_processor,
                gen_min_pixels=gen_min_pixels,
                gen_max_pixels=gen_max_pixels,
                gen_max_native_pixels=gen_max_native_pixels,
                und_min_pixels=und_min_pixels,
                und_max_pixels=und_max_pixels,
                interleaved_min_pixels=interleaved_min_pixels,
                interleaved_max_pixels=interleaved_max_pixels,
                cfg_drop_rate=cfg_drop_rate,
                editing_cfg_drop_rate=editing_cfg_drop_rate,
                enable_generation_instruction=enable_generation_instruction,
                packing_seq_length=seq_length,
                square_crop=square_crop,
                enable_und_bidirection=enable_und_bidirection,
                editing_encode_type=editing_encode_type,
                enable_think=enable_think,
                batch_schedule=batch_schedule,
                batch_schedule_strict=batch_schedule_strict,
                i2i_stream=(
                    stream_name
                    if stream_name in TransfusionTaskEncoder.I2I_STREAMS
                    else None
                ),
                masked_i2i_config=masked_i2i,
                editing_drop_trailing_clean_copy=editing_drop_trailing_clean_copy,
                editing_degrade_config=editing_degrade,
            )

        if data_streams and batch_schedule:
            from data.transfusion.multi_stream_provider import (
                MultiStreamEnergonProvider,
            )
            dataset_cfg = MultiStreamEnergonProvider(
                streams=data_streams,
                schedule=batch_schedule,
                seq_length=seq_length,
                micro_batch_size=micro_batch_size,
                global_batch_size=global_batch_size,
                num_workers=num_workers,
                packing_buffer_size=packing_buffer_size,
                shuffle_buffer_size=shuffle_buffer_size,
                task_encoder_factory=_make_task_encoder,
                dataloader_save=dataloader_save,
                dataloader_resume_mode=dataloader_resume_mode,
                dataloader_timeout_seconds=dataloader_timeout_seconds,
                batch_schedule_strict=batch_schedule_strict,
            )
        else:
            dataset_cfg = EnergonProvider(
                seq_length=seq_length,
                path=(
                    train_data_path[0]
                    if isinstance(train_data_path, list)
                    else train_data_path
                ),
                micro_batch_size=micro_batch_size,
                global_batch_size=global_batch_size,
                num_workers=num_workers,
                dataloader_type="external",
                dataloader_save=dataloader_save,
                dataloader_resume_mode=dataloader_resume_mode,
                task_encoder=_make_task_encoder(
                    batch_schedule=batch_schedule,
                    batch_schedule_strict=batch_schedule_strict,
                ),
            )
    else:
        # TODO: 写个mock provider 用于快速调试
        raise NotImplementedError

    cfg = ConfigContainer(
        model=model_cfg,
        train=TrainingConfig(
            train_iters=train_iters,
            eval_interval=eval_interval,
            eval_iters=32,
            global_batch_size=global_batch_size,
            micro_batch_size=micro_batch_size,
            manual_gc=True,
            manual_gc_interval=100,
            manual_gc_eval=100,
        ),
        optimizer=opt_config,
        scheduler=scheduler,
        ddp=DistributedDataParallelConfig(
            check_for_nan_in_grad=check_for_nan_in_grad,
            grad_reduce_in_fp32=grad_reduce_in_fp32,
            overlap_grad_reduce=overlap_grad_reduce,
            overlap_param_gather=overlap_param_gather,
            average_in_collective=average_in_collective,
            data_parallel_sharding_strategy=data_parallel_sharding_strategy,
            use_distributed_optimizer=use_distributed_optimizer,
            use_megatron_fsdp=use_megatron_fsdp,
        ),
        dataset=dataset_cfg,
        logger=LoggerConfig(
            log_interval=10,
            tensorboard_dir=tensorboard_dir,
            log_timers_to_tensorboard=True,
        ),
        # The data pipeline owns the real HF tokenizer. Bridge only needs its
        # vocabulary size for model/tokenizer consistency checks.
        tokenizer=TokenizerConfig(
            tokenizer_type="NullTokenizer",
            vocab_size=int(model_cfg.vocab_size),
        ),
        checkpoint=CheckpointConfig(
            pretrained_checkpoint=pretrained_checkpoint,
            save_interval=save_interval,
            save=checkpoint_dir,
            load=checkpoint_dir,
            ckpt_format="torch_dist",
            fully_parallel_save=True,
            dist_ckpt_optim_fully_reshardable=True,
            dist_ckpt_strictness="log_unexpected",
        ),
        rng=RNGConfig(seed=1234),
        comm_overlap=comm_overlap_config,
        mixed_precision=precision_config,
    )

    # ViT 单独学习率: 通过 _vision_lr 属性让 Bridge setup.py 自动构建 optimizer_overrides
    if vision_lr is not None:
        cfg._vision_lr = vision_lr
        cfg._vision_min_lr = vision_min_lr if vision_min_lr is not None else min_lr

    return cfg
