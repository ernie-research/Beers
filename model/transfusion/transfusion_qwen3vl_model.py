""""""

import copy
import logging
import math

import torch
import torch.nn as nn
from megatron.core import InferenceParams, mpu, tensor_parallel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
)

from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig as Qwen3VLConfigHF

# 复用原版的底层组件
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.text_model import Qwen3VLGPTModel
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.transformer_config import Qwen3VLTransformerConfig
from megatron.bridge.utils.common_utils import hook_hf_module_setattr_for_tp_grad_sync

from model.transfusion.qwen3_vl_vision import Qwen3VLVisionModel
from model.transfusion.hi_gate import HiGate
from model.transfusion.hi_gate_monitor import get_monitor as get_hi_gate_monitor


logger = logging.getLogger(__name__)


def _recursive_sharded_state_dict(module, prefix, sharded_offsets, metadata, tp_group):
    """Build a sharded state dict without stopping at plain nn.Module containers."""
    if hasattr(module, "sharded_state_dict"):
        return module.sharded_state_dict(
            prefix=prefix,
            sharded_offsets=sharded_offsets,
            metadata=metadata,
        )

    direct_state = {}
    module._save_to_state_dict(direct_state, "", keep_vars=True)
    sharded_state = make_sharded_tensors_for_checkpoint(
        direct_state,
        prefix,
        sharded_offsets=sharded_offsets,
        tp_group=tp_group,
        dp_cp_group=metadata["dp_cp_group"],
    )
    for name, child in module.named_children():
        sharded_state.update(
            _recursive_sharded_state_dict(
                child,
                f"{prefix}{name}.",
                sharded_offsets,
                metadata,
                tp_group,
            )
        )
    return sharded_state

# PP (Pipeline Parallelism) 支持:
# - image_mask: 在所有 stage 上从 image_input_mask/input_ids 重建
# - _gen_time_emb: TimestepEmbedder 在 post_process stage 上也创建
# - 注意: ViT 模式下暂不支持 PP > 1（需要跨 stage 传递 ViT 特征）


def timestep_embedding(t, dim, max_period=10000):
    """Sinusoidal timestep embedding (matching the reference implementation)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
    )
    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations via sinusoidal encoding + MLP."""

    def __init__(self, hidden_size, frequency_embedding_size=256, max_period=10000):
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.normal_(self.mlp[2].weight, std=0.02)

    def forward(self, t):
        """t: [B,]"""
        t_freq = timestep_embedding(t, self.frequency_embedding_size, self.max_period)
        t_freq = t_freq.to(self.mlp[0].weight.dtype)
        return self.mlp(t_freq)


class DoubleTimestepEmbedder(nn.Module):
    """双路 time embedding，分别给 low/high 两级 diffusion head 提供 AdaLN 条件。"""

    def __init__(self, frequency_embedding_size=32, max_period=10000, config=None):
        """初始化 low/high 两路 MLP。"""
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.max_period = max_period
        _cp_kwargs = {"config": config} if config is not None else {}

        self.low_fc1 = tensor_parallel.ColumnParallelLinear(
            frequency_embedding_size, frequency_embedding_size,
            bias=True, gather_output=True,
            init_method=lambda x: nn.init.normal_(x, std=0.02),
            **_cp_kwargs,
        )
        self.low_fc1.sequence_parallel = False
        self.low_act = nn.GELU()
        # fc2 is zero-init (bias is already zero) so both outputs are exactly 0
        # at init; fc1 stays random so fc2 still receives non-zero gradients.
        self.low_fc2 = tensor_parallel.ColumnParallelLinear(
            frequency_embedding_size, frequency_embedding_size,
            bias=True, gather_output=True,
            init_method=nn.init.zeros_,
            **_cp_kwargs,
        )
        self.low_fc2.sequence_parallel = False

        self.high_fc1 = tensor_parallel.ColumnParallelLinear(
            frequency_embedding_size, frequency_embedding_size,
            bias=True, gather_output=True,
            init_method=lambda x: nn.init.normal_(x, std=0.02),
            **_cp_kwargs,
        )
        self.high_fc1.sequence_parallel = False
        self.high_act = nn.GELU()
        self.high_fc2 = tensor_parallel.ColumnParallelLinear(
            frequency_embedding_size, frequency_embedding_size,
            bias=True, gather_output=True,
            init_method=nn.init.zeros_,
            **_cp_kwargs,
        )
        self.high_fc2.sequence_parallel = False

    def forward(self, t):
        """t: [B,] → (low_emb, high_emb) 各 [B, freq_dim]."""
        t_freq = timestep_embedding(t, self.frequency_embedding_size, self.max_period)
        t_freq = t_freq.to(self.low_fc1.weight.dtype)
        # print(f"DEBUG: t_freq_max:{t_freq.max()}, t_freq_min:{t_freq.min()}")
        low_h, _ = self.low_fc1(t_freq)
        # print(f"DEBUG: low_h_max:{low_h.max()}, low_h_min:{low_h.min()}")
        low_h = self.low_act(low_h)
        # print(f"DEBUG: low_h_max:{low_h.max()}, low_h_min:{low_h.min()}")
        low_h, _ = self.low_fc2(low_h)
        # print(f"DEBUG: low_h_max:{low_h.max()}, low_h_min:{low_h.min()}")

        high_h, _ = self.high_fc1(t_freq)
        high_h = self.high_act(high_h)
        high_h, _ = self.high_fc2(high_h)

        return (low_h, high_h)


class TransfusionQwen3VLModel(MegatronModule):
    _BASE_CHECKPOINT_MISSING_PREFIXES = (
        "time_embeddings.",
        "time_token.",
        "cheers_time_embeddings.",
        "diffusion_head_low.",
        "diffusion_head_high.",
        "diffusion_head_high_post.",
        "cheers_hi_gate.",
    )
    _BASE_CHECKPOINT_MISSING_KEYS = {
        "vit_channel_mean",
        "vit_channel_std",
        "vit_stats_count",
    }

    def __init__(
        self,
        language_transformer_config: Qwen3VLTransformerConfig,
        language_transformer_layer_spec: ModuleSpec,
        vision_transformer_config: Qwen3VLConfigHF,
        parallel_output: bool = True,
        pre_process: bool = True,
        post_process: bool = True,
        add_encoder: bool = True,
        add_decoder: bool = True,
    ) -> None:
        super().__init__(config=language_transformer_config)

        self.pre_process = pre_process
        self.post_process = post_process
        self.add_encoder = add_encoder
        self.add_decoder = add_decoder

        # 原版初始化逻辑...
        self.encoder_hidden_state = None
        self.vision_model = None
        self.language_model = None
        self.image_token_id = language_transformer_config.image_token_id
        self.video_token_id = language_transformer_config.video_token_id
        self.vision_start_token_id = language_transformer_config.vision_start_token_id

        self.share_embeddings_and_output_weights = False
        lm_hidden_size = language_transformer_config.hidden_size

        if self.pre_process:
            self.time_embeddings = TimestepEmbedder(lm_hidden_size)

        if self.pre_process:
            # 完整保留 Qwen3-VL 的原版视觉编码器
            self.vision_model = Qwen3VLVisionModel._from_config(vision_transformer_config)
            # 0 is patch embedding; N is the output of the Nth ViT block.
            self.hi_gate_high_info_layer = int(
                getattr(language_transformer_config, "hi_gate_high_info_layer", 0)
            )
            if getattr(language_transformer_config, "vit_recompute", False):
                self.vision_model.gradient_checkpointing_enable()
                disabled_blocks = [
                    i for i, block in enumerate(self.vision_model.blocks)
                    if not getattr(block, "gradient_checkpointing", False)
                ]
                if disabled_blocks:
                    raise RuntimeError(
                        "vit_recompute was enabled but gradient checkpointing "
                        f"did not reach vision blocks: {disabled_blocks}"
                    )
            hook_hf_module_setattr_for_tp_grad_sync(self.vision_model)
            if torch.cuda.is_available():
                self.vision_model = self.vision_model.to("cuda")

            # Timestep Embedder
            # 注意: 必须在 language_model 之前定义，使 named_parameters() 的顺序
            # 贴近前向执行顺序 (vision → time_emb → LM → diff_head)，
            # 否则 Megatron DDP overlap_grad_reduce 的 bucket 分配会错配。
            self.time_token = TimestepEmbedder(lm_hidden_size)  # 替换 <time> token 的 embedding
            self.time_token_id = getattr(language_transformer_config, "time_token_id", 151661)

        self.language_model = Qwen3VLGPTModel(
            config=language_transformer_config,
            transformer_layer_spec=language_transformer_layer_spec,
            vocab_size=language_transformer_config.vocab_size,
            max_sequence_length=language_transformer_config.language_max_sequence_length,
            parallel_output=parallel_output,
            position_embedding_type="mrope",
            rotary_percent=language_transformer_config.rotary_percent,
            pre_process=self.pre_process,
            post_process=self.post_process,
            rotary_base=language_transformer_config.rotary_base,
            fp16_lm_cross_entropy=language_transformer_config.fp16_lm_cross_entropy,
            share_embeddings_and_output_weights=language_transformer_config.share_embeddings_and_output_weights,
            scatter_embedding_sequence_parallel=False,
        )

        # Per-channel ViT feature normalization (running statistics)
        vit_dim = language_transformer_config.vision_config.hidden_size  # 1024
        self.register_buffer("vit_channel_mean", torch.zeros(vit_dim))
        self.register_buffer("vit_channel_std", torch.ones(vit_dim))
        self.register_buffer("vit_stats_count", torch.zeros(1))  # 已累积的 batch 数
        self._vit_stats_momentum = 0.01

        # 新增: Diffusion 输出头
        if self.post_process:
            lm_dim = language_transformer_config.hidden_size

            # === Cheers 模式: AdLN 两级 DiT head (pixel 空间扩散) ===
            from model.transfusion.diffusion_head_m import (
                PostProjectionTransformerMegatron,
                UMMGenProjectorMegatron,
                replicated_init_rng,
            )

            self.AdLN_dim = getattr(
                language_transformer_config, "AdLN_dim", 1024
            )
            _diffusion_head_recompute = getattr(
                language_transformer_config, "diffusion_head_recompute", False
            )
            vit_dim = language_transformer_config.vision_config.hidden_size
            vit_head = language_transformer_config.vision_config.num_heads
            cheers_diff_out_dim = 3 * 16 * 16

            # The main LLM may use sequence parallelism, but the custom heads
            # consume a gathered, replicated sequence. HiGate / time-embedding
            # TP linears therefore use ordinary tensor-parallel collectives;
            # the DiT heads are not tensor parallel at all (each TP rank holds
            # a full replica, initialized identically via replicated_init_rng).
            custom_head_config = copy.copy(language_transformer_config)
            custom_head_config.sequence_parallel = False

            self.cheers_time_embeddings = DoubleTimestepEmbedder(
                frequency_embedding_size=self.AdLN_dim,
                config=custom_head_config,
            )

            _llm_num_heads = getattr(
                language_transformer_config, "num_attention_heads",
                getattr(language_transformer_config, "num_heads", 28),
            )
            _llm_num_kv_heads = getattr(
                language_transformer_config, "num_key_value_heads",
                getattr(language_transformer_config, "num_query_groups", 4),
            )
            _spatial_merge_size = getattr(
                language_transformer_config.vision_config, "spatial_merge_size", 2
            )
            _diff_low_layers = getattr(
                language_transformer_config, "diffusion_head_low_layers", 4
            )
            _diff_high_layers = getattr(
                language_transformer_config, "diffusion_head_high_layers", 6
            )
            _diff_high_post_layers = getattr(
                language_transformer_config,
                "diffusion_head_high_post_layers",
                0,
            )
            # One switch for every DiT attention layer (low/high/high_post).
            _diff_qk_norm = bool(
                getattr(language_transformer_config, "diffusion_head_qk_norm", True)
            )
            with replicated_init_rng(0):
                self.diffusion_head_low = UMMGenProjectorMegatron(
                    embed_dim=lm_dim,
                    num_attention_heads=_llm_num_heads,
                    num_key_value_heads=_llm_num_kv_heads,
                    patch_size=_spatial_merge_size,
                    output_dim=vit_dim,
                    layers_num=_diff_low_layers,     #### diffusion head 层数 (yaml: diffusion_head_low_layers) ####
                    config=custom_head_config,
                    final_conv_type="none",
                    recompute=_diffusion_head_recompute,
                    adaln_dim=self.AdLN_dim,
                    zero_init_final_layer=False,
                    qk_norm=_diff_qk_norm,
                )
            self.hi_gate_drop_prob = float(
                getattr(language_transformer_config, "hi_gate_drop_prob", 0.0)
            )
            if not 0.0 <= self.hi_gate_drop_prob < 1.0:
                raise ValueError(
                    "hi_gate_drop_prob must be in [0, 1), got "
                    f"{self.hi_gate_drop_prob!r}"
                )
            self.cheers_hi_gate = HiGate(
                embed_dim=vit_dim,
                config=custom_head_config,
            )
            with replicated_init_rng(1):
                self.diffusion_head_high = UMMGenProjectorMegatron(
                    embed_dim=vit_dim,
                    num_attention_heads=vit_head,
                    num_key_value_heads=vit_head,
                    patch_size=1,
                    output_dim=cheers_diff_out_dim,
                    layers_num=_diff_high_layers,    #### diffusion head 层数 (yaml: diffusion_head_high_layers) ####
                    config=custom_head_config,
                    final_conv_type="none",
                    recompute=_diffusion_head_recompute,
                    adaln_dim=self.AdLN_dim,
                    qk_norm=_diff_qk_norm,
                )
            self.diffusion_head_high_post = None
            if _diff_high_post_layers > 0:
                with replicated_init_rng(2):
                    self.diffusion_head_high_post = PostProjectionTransformerMegatron(
                        hidden_size=cheers_diff_out_dim,
                        num_attention_heads=vit_head,
                        num_key_value_heads=vit_head,
                        layers_num=_diff_high_post_layers,
                        config=custom_head_config,
                        recompute=_diffusion_head_recompute,
                        qk_norm=_diff_qk_norm,
                    )
                logger.info(
                    "Enabled %d post-projection Transformer layers at hidden size %d",
                    _diff_high_post_layers,
                    cheers_diff_out_dim,
                )

            # PP 支持: post_process stage 也需要 TimestepEmbedder
            if not self.pre_process and not hasattr(self, "time_embeddings"):
                self.time_embeddings = TimestepEmbedder(lm_hidden_size)

            # 1. 定义前向预钩子 (Pre-Hook)
            def capture_hidden_states_hook(module, args):
                # args 是个元组，args[0] 就是送到 LM Head 之前的干净 hidden_states
                self._captured_hidden_states = args[0]
                return args

            # 2. 递归寻找并挂载

            def register_hook_to_lm_head(model_module):
                if hasattr(model_module, "output_layer"):
                    model_module.output_layer.register_forward_pre_hook(capture_hidden_states_hook)
                    return True
                for child in model_module.children():
                    if register_hook_to_lm_head(child):
                        return True
                return False

            # 执行挂载！
            register_hook_to_lm_head(self.language_model)

        self.share_embeddings_and_output_weights = self.language_model.share_embeddings_and_output_weights

    @classmethod
    def _is_allowed_base_missing_key(cls, key: str) -> bool:
        return key in cls._BASE_CHECKPOINT_MISSING_KEYS or key.startswith(
            cls._BASE_CHECKPOINT_MISSING_PREFIXES
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Allow only parameters intentionally absent from a base Qwen-VL checkpoint.

        Megatron Bridge retries failed strict loads with ``strict=False`` for
        Transformer Engine compatibility. Enforce this allowlist in both modes
        so that retry cannot hide a missing ViT or backbone
        weight. PyTorch still raises all tensor size mismatches.
        """
        incompatible = super().load_state_dict(
            state_dict,
            strict=False,
            assign=assign,
        )
        missing_keys = list(incompatible.missing_keys)
        unexpected_keys = list(incompatible.unexpected_keys)
        invalid_missing = [
            key
            for key in missing_keys
            if not self._is_allowed_base_missing_key(key)
        ]
        invalid_unexpected = [
            key
            for key in unexpected_keys
            if not key.endswith("_extra_state")
        ]
        if invalid_missing or invalid_unexpected:
            raise RuntimeError(
                "Checkpoint is incompatible with TransfusionQwen3VLModel: "
                f"missing={invalid_missing[:20]}, "
                f"unexpected={invalid_unexpected[:20]}"
            )
        if missing_keys:
            logger.warning(
                "Initializing %d Transfusion-only checkpoint keys from the "
                "model initializer; backbone/ViT keys were loaded strictly",
                len(missing_keys),
            )
        return incompatible

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Preserve TP sharding below the plain nn.Module custom-head containers."""
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        sharded_state = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        tp_group = (
            self.tp_group
            if hasattr(self, "tp_group")
            else mpu.get_tensor_model_parallel_group()
        )

        custom_roots = (
            "time_embeddings",
            "time_token",
            "cheers_time_embeddings",
            "diffusion_head_low",
            "diffusion_head_high",
            "diffusion_head_high_post",
            "cheers_hi_gate",
        )
        for name in custom_roots:
            module = getattr(self, name, None)
            if module is None:
                continue

            module_prefix = f"{prefix}{name}."
            for key in tuple(sharded_state):
                if key.startswith(module_prefix):
                    del sharded_state[key]
            sharded_state.update(
                _recursive_sharded_state_dict(
                    module,
                    module_prefix,
                    sharded_offsets,
                    metadata,
                    tp_group,
                )
            )

        return sharded_state

    def shared_embedding_or_output_weight(self):
        """This is a convenience method to surface the language model's word embeddings, which is
        necessary for `finalize_model_grads._allreduce_word_embedding_grads`."""
        if self.add_decoder:
            return self.language_model.shared_embedding_or_output_weight()
        return None

    def set_input_tensor(self, input_tensor) -> None:
        # This is usually handled in schedules.py but some inference code still
        # gives us non-lists or None
        if not isinstance(input_tensor, list):
            input_tensor = [input_tensor]
        assert len(input_tensor) == 1, "input_tensor should only be length 1 for Qwen3VL"

        if self.pre_process:
            self.encoder_hidden_state = input_tensor[0]
        else:
            self.language_model.set_input_tensor(input_tensor[0])

    def freeze(
        self,
        freeze_language_model: bool,
        freeze_vision_model: bool,
        freeze_vision_projection: bool,
    ):
        """Freeze model modules.

        Make specific modules non-trainable by setting requires_grad to False.

        Args:
            freeze_language_model (bool): Freeze the language model module.
            freeze_vision_model (bool): Freeze the vision model module (patch_embed, blocks, pos_embed).
            freeze_vision_projection (bool): Freeze the vision projection modules (merger and deepstack_merger_list).
        """
        modules = []

        if freeze_language_model and self.language_model is not None:
            modules.append(self.language_model)

        if freeze_vision_model and self.vision_model is not None:
            # Freeze vision encoder components (patch_embed, blocks, pos_embed, rotary_pos_emb)
            if hasattr(self.vision_model, "patch_embed"):
                modules.append(self.vision_model.patch_embed)
            if hasattr(self.vision_model, "blocks"):
                modules.append(self.vision_model.blocks)
            if hasattr(self.vision_model, "pos_embed"):
                modules.append(self.vision_model.pos_embed)
            if hasattr(self.vision_model, "rotary_pos_emb"):
                modules.append(self.vision_model.rotary_pos_emb)

        if freeze_vision_projection and self.vision_model is not None:
            # Freeze vision projection components (merger and deepstack_merger_list)
            if hasattr(self.vision_model, "merger"):
                modules.append(self.vision_model.merger)
            if hasattr(self.vision_model, "deepstack_merger_list"):
                modules.append(self.vision_model.deepstack_merger_list)

        for module in modules:
            for param in module.parameters():
                param.requires_grad = False

    def freeze_diffusion_head_high_last_3_layers_and_b(self) -> None:
        """Freeze the last three high-head transformer blocks and its output layer."""
        high_head = getattr(self, "diffusion_head_high", None)
        if high_head is None:
            raise RuntimeError(
                "Cannot freeze diffusion_head_high tail because this model stage "
                "does not contain diffusion_head_high"
            )

        high_layers = getattr(high_head, "diffusion_head_a", None)
        if high_layers is None or len(high_layers) < 3:
            layer_count = 0 if high_layers is None else len(high_layers)
            raise ValueError(
                "freeze_diffusion_head_high_last_3_layers_and_b requires at least "
                f"3 diffusion_head_high layers, found {layer_count}"
            )

        output_layer = getattr(high_head, "diffusion_head_b", None)
        if output_layer is None:
            raise RuntimeError("diffusion_head_high has no output layer to freeze")

        frozen_modules = list(high_layers[-3:]) + [output_layer]
        frozen_parameter_count = 0
        for module in frozen_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(False)
                frozen_parameter_count += parameter.numel()

        logger.info(
            "Froze diffusion_head_high.diffusion_head_a layers [%d:%d] and "
            "diffusion_head_high.diffusion_head_b (%d parameters)",
            len(high_layers) - 3,
            len(high_layers),
            frozen_parameter_count,
        )

    def freeze_hi_gate(self) -> None:
        """Freeze the whole cheers_hi_gate module.

        Covers the gate MLP (gate_fc1/gate_fc2) plus hi_info_norm and the output
        layer_norm, i.e. the fusion of the low-resolution path with the
        high-resolution residual is held exactly at its checkpoint/init value
        while the rest of the model keeps training.
        """
        hi_gate = getattr(self, "cheers_hi_gate", None)
        if hi_gate is None:
            raise RuntimeError(
                "Cannot freeze cheers_hi_gate because this model stage does not "
                "contain cheers_hi_gate"
            )

        frozen_parameter_count = 0
        for parameter in hi_gate.parameters():
            parameter.requires_grad_(False)
            frozen_parameter_count += parameter.numel()

        logger.info(
            "Froze cheers_hi_gate (%d parameters)", frozen_parameter_count
        )

    def freeze_cheers_time_embeddings(self) -> None:
        """Freeze the low/high DoubleTimestepEmbedder (cheers_time_embeddings)."""
        time_embeddings = getattr(self, "cheers_time_embeddings", None)
        if time_embeddings is None:
            raise RuntimeError(
                "Cannot freeze cheers_time_embeddings because this model stage "
                "does not contain cheers_time_embeddings"
            )

        frozen_parameter_count = 0
        for parameter in time_embeddings.parameters():
            parameter.requires_grad_(False)
            frozen_parameter_count += parameter.numel()

        logger.info(
            "Froze cheers_time_embeddings (%d parameters)", frozen_parameter_count
        )

    def train_only_hi_gate_and_diffusion_head_high(self) -> None:
        """Freeze everything except hi_gate and the complete high-head path."""
        trainable_modules = {}
        for module_name in ("cheers_hi_gate", "diffusion_head_high"):
            module = getattr(self, module_name, None)
            if module is None:
                raise RuntimeError(
                    "Cannot enable train_only_hi_gate_and_diffusion_head_high because "
                    f"this model stage does not contain {module_name}"
                )
            trainable_modules[module_name] = module
        post_head = getattr(self, "diffusion_head_high_post", None)
        if post_head is not None:
            trainable_modules["diffusion_head_high_post"] = post_head

        for parameter in self.parameters():
            parameter.requires_grad_(False)

        trainable_parameter_count = 0
        for module in trainable_modules.values():
            for parameter in module.parameters():
                parameter.requires_grad_(True)
                trainable_parameter_count += parameter.numel()

        trainable_prefixes = tuple(
            f"{module_name}." for module_name in trainable_modules
        )
        unexpected_trainable = [
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
            and not name.startswith(trainable_prefixes)
        ]
        if unexpected_trainable:
            raise RuntimeError(
                "train_only_hi_gate_and_diffusion_head_high left unexpected "
                f"trainable parameters: {unexpected_trainable[:20]}"
            )

        logger.info(
            "Training only cheers_hi_gate and the complete diffusion_head_high path "
            "(%d trainable parameters)",
            trainable_parameter_count,
        )

    def _sample_hi_gate_keep_mask(self, image_sizes: torch.Tensor):
        """Sample a per-image keep mask for HiGate's high-resolution residual.

        Returns ``None`` when the residual is always kept (eval, or a drop
        probability of 0), so the fused path stays allocation-free by default.

        The draw uses the default CUDA RNG, which Megatron keeps identical
        across tensor-parallel ranks and distinct across data-parallel ranks
        (``model_parallel_cuda_manual_seed``). Every TP rank therefore drops the
        same images while different DP ranks drop different ones. HiGate is not
        inside a recompute region, so a single draw per forward is safe.

        Args:
            image_sizes: [num_images] raw-resolution token count (H*W) per
                generated image, matching the packing of the HiGate inputs.

        Returns:
            [total_tokens, 1] float mask, or None.
        """
        if not self.training or self.hi_gate_drop_prob <= 0.0:
            return None
        keep = (
            torch.rand(image_sizes.shape[0], device=image_sizes.device)
            >= self.hi_gate_drop_prob
        )
        return keep.float().repeat_interleave(image_sizes).unsqueeze(-1)

    @staticmethod
    def _un_merge_block_all(tokens: torch.Tensor, grid_thw: torch.Tensor, spatial_merge_size: int = 2):
        """将 ViT 输出的 merge-block 顺序转为 raster 顺序。

        Qwen3-VL ViT 内部将 patch 按 2x2 merge-block 分组排列，
        RAE 的 GSB squeeze 权重是在 raster 顺序上训练的，因此送入 GSB 前需要 unshuffle。

        与 RAE Qwen3VLEncoder._un_merge_block (rae/src/stage1/encoders/qwen3_vl_vision.py:571) 保持一致。

        Args:
            tokens: [total_vis_tokens, D] — 所有图像 ViT token 的拼接
            grid_thw: [num_images, 3] — 每张图的 (T, H, W) patch grid
            spatial_merge_size: merge block 大小 (Qwen3-VL 默认 2)

        Returns:
            [total_vis_tokens, D] — raster 顺序的 token
        """
        MS = spatial_merge_size
        D = tokens.shape[-1]
        # 按图切分
        token_counts = (grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).tolist()
        splits = tokens.split(token_counts, dim=0)
        out = []
        for img_tokens, thw in zip(splits, grid_thw):
            h_p, w_p = int(thw[1]), int(thw[2])
            t = img_tokens.reshape(h_p // MS, w_p // MS, MS, MS, D)
            t = t.permute(0, 2, 1, 3, 4)  # (h_p//MS, MS, w_p//MS, MS, D)
            out.append(t.reshape(h_p * w_p, D))
        return torch.cat(out, dim=0)

    def _visualize_vision_data(self, vision_data, image_grid_thw):
        """将 packed vision_data 从 merge-block 顺序还原为 raster 顺序的 pixel patches。

        cheers 模式用于获取 image_x0 target（clean RGB patch 序列）。
        输出: [total_raw_tokens, C*P*P] 即 [N, 768] (C=3, P=16)。
        """
        C, TP = 3, 2
        P = 16
        MS = 2

        unique_shapes = image_grid_thw.unique(dim=0)
        if len(unique_shapes) == 1:
            T = int(unique_shapes[0, 0])
            H, W = int(unique_shapes[0, 1]), int(unique_shapes[0, 2])
            H_blocks, W_blocks = H // MS, W // MS
            n_imgs = image_grid_thw.shape[0]

            patches = vision_data.reshape(
                n_imgs, T, H_blocks, W_blocks, MS, MS, C, TP, P, P
            )
            inv_perm = [0, 1, 7, 6, 2, 4, 8, 3, 5, 9]
            patches = patches.permute(*inv_perm)
            patches = patches.reshape(n_imgs, T * TP, C, H * P, W * P)
            imgs = patches[:, 0]  # [n_imgs, C, H*P, W*P]
            imgs = imgs.reshape(n_imgs, C, H, P, W, P)
            imgs = imgs.permute(0, 2, 4, 1, 3, 5)  # [n_imgs, H, W, C, P, P]
            imgs = imgs.reshape(n_imgs * H * W, C * P * P)
            return imgs.to(vision_data.device, dtype=vision_data.dtype)
        else:
            token_counts = (
                image_grid_thw[:, 0] * image_grid_thw[:, 1] * image_grid_thw[:, 2]
            ).tolist()
            splits = vision_data.split(token_counts, dim=0)
            img_patches_list = []

            for img_tokens, thw in zip(splits, image_grid_thw):
                T = int(thw[0])
                H, W = int(thw[1]), int(thw[2])
                H_blocks, W_blocks = H // MS, W // MS
                patches = img_tokens.reshape(
                    T, H_blocks, W_blocks, MS, MS, C, TP, P, P
                )
                inv_perm = [0, 6, 5, 1, 3, 7, 2, 4, 8]
                patches = patches.permute(*inv_perm)
                patches = patches.reshape(T * TP, C, H * P, W * P)
                img = patches[0]  # [C, H*P, W*P]
                img_patches = img.reshape(C, H, P, W, P)
                img_patches = img_patches.permute(1, 3, 0, 2, 4)
                img_patches = img_patches.reshape(H * W, C * P * P)
                img_patches_list.append(img_patches)

            return torch.cat(img_patches_list, dim=0).to(
                vision_data.device, dtype=vision_data.dtype
            )

    def _prepare_vision_embeds(
        self,
        merged_vision_embeds: torch.Tensor,
        image_generate_mask: torch.Tensor,
        image_understand_mask: torch.Tensor,
        total_img_und_mask=None,
    ):
        """Cheers: 组装最终 vision embeddings。

        gen tokens 直接用 merged ViT 特征（已是 LLM dim），噪声已在 ViT 之前添加，
        image_x0 也在 forward 中预先计算。

        Args:
            merged_vision_embeds:  [total_merged_tokens, hidden_merged]  spatial merge 后的输出
            image_generate_mask:   bool，与 merged_vision_embeds 等长
            image_understand_mask: bool，与 merged_vision_embeds 等长
            total_img_und_mask:    bool, 与 total img len 等长

        Returns:
            vision_embeds:  [num_output_tokens, hidden_lang]  统一到 LLM hidden dim 的最终 vision 特征
            image_x0:       cheers 始终返回 None（已在 forward ViT 段计算保存）
        """
        target_dtype = merged_vision_embeds.dtype
        gen_embeds = merged_vision_embeds[image_generate_mask]

        # 理解任务
        if merged_vision_embeds.numel() > 0:
            und_embeds = merged_vision_embeds[image_understand_mask]
        else:
            und_embeds = merged_vision_embeds
        und_embeds = und_embeds.to(target_dtype)

        # 组装
        if merged_vision_embeds.numel() > 0:
            hidden_dim = und_embeds.shape[-1]
        elif gen_embeds.numel() > 0:
            hidden_dim = gen_embeds.shape[-1]
        else:
            hidden_dim = self.language_model.config.hidden_size

        new_vision_embeds = torch.zeros(
            (total_img_und_mask.shape[0], hidden_dim),
            dtype=target_dtype,
            device=(
                gen_embeds.device if gen_embeds.numel() > 0
                else und_embeds.device if und_embeds.numel() > 0
                else total_img_und_mask.device
            ),
        )
        if und_embeds.numel() > 0:
            new_vision_embeds[total_img_und_mask] = und_embeds
        if gen_embeds.numel() > 0:
            gen_positions = ~total_img_und_mask.bool()
            if gen_positions.any():
                new_vision_embeds[gen_positions] = gen_embeds
        # cheers 不返回 image_x0（已在 forward ViT 段计算保存）
        return new_vision_embeds, None

    def forward(
        self,
        # ----- 以下参数顺序完全对齐原版 Qwen3VLModel -----
        input_ids: torch.Tensor,
        position_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
        inference_params: InferenceParams = None,
        packed_seq_params: PackedSeqParams = None,
        extra_block_kwargs: dict = None,
        pixel_values: torch.Tensor = None,
        pixel_values_videos: torch.Tensor = None,
        image_grid_thw: torch.Tensor = None,
        video_grid_thw: torch.Tensor = None,
        image_input_mask: torch.Tensor = None,
        # ----- 以下为 Transfusion 训练专属新增参数 -----
        timesteps_samples: torch.Tensor = None,  # [num_images] 每张图一个时间步
        timesteps: torch.Tensor = None,  # 每个token对应的时间步
        sigmas: torch.Tensor = None,  # [Total_Image_Tokens] 直接 sigma，shift 采样时优先使用
        noise: torch.Tensor = None,
        low_freq_input: torch.Tensor = None,  # Optional low-frequency attenuated input; x0 target stays clean.
        diff_scheduler: callable = None,  # 外部传入的加噪函数！
        image_generate_mask=None,
        image_understand_mask=None,
        total_img_und_mask=None,
        max_image_gen_seq_len: int = 0,
        task_type: torch.Tensor = None,
        predict_x0: bool = False,  # predict x0 instead of velocity (JiT style)
        hi_gate_monitor=None,
    ) -> dict:
        assert pixel_values_videos is None and video_grid_thw is None, "not support video now"
        assert inference_params is None, "not support inference"

        # Cheers: 双路 time embedding (low, high) 给两级 DiT head
        self._gen_time_emb = None
        if timesteps is not None:
            self._gen_time_emb = self.cheers_time_embeddings(timesteps)

        vision_grid_thw = None
        vision_data = None
        deepstack_feature_lists = None

        # 【PP 支持】image_mask 在所有 stage 上都需要，从函数参数重建
        image_mask = None
        if image_input_mask is not None:
            image_mask = image_input_mask
        elif image_grid_thw is not None and input_ids is not None:
            image_mask = (input_ids == self.image_token_id).contiguous()

        # 【新增】：用于保存给 Pipeline 算 Loss 的干净特征
        image_x0 = None

        if self.pre_process:
            if image_grid_thw is not None:
                vision_grid_thw = image_grid_thw
                vision_data = pixel_values

            vision_embeds = None
            merged_vision_embeds = None

            if vision_grid_thw is not None and vision_grid_thw.shape[0] > 0 and vision_data is not None:
                # === Cheers: 先提取 x0 target，加噪，再过 ViT ===
                if image_generate_mask is not None and image_generate_mask.any():
                    image_x0 = self._visualize_vision_data(
                        vision_data, vision_grid_thw
                    ).detach()
                if low_freq_input is not None:
                    # Capture x0 from clean pixels above, then corrupt only the
                    # diffusion input before its Gaussian-noise interpolation.
                    vision_data = low_freq_input
                if timesteps is not None and noise is not None:
                    if sigmas is not None:
                        vision_data = diff_scheduler.add_noise_batch_packing_direct(
                            original_samples=vision_data,
                            noise=noise,
                            sigmas=sigmas,
                        ).to(vision_data.dtype)
                    else:
                        vision_data = diff_scheduler.add_noise_batch_packing(
                            original_samples=vision_data,
                            noise=noise,
                            timesteps=timesteps,
                        ).to(vision_data.dtype)

                vision_embeds, merged_vision_embeds, deepstack_feature_lists, \
                    self._cheers_patch_embed_features = \
                    self.vision_model(
                        hidden_states=vision_data,
                        grid_thw=vision_grid_thw,
                        patch_embed_output=True,
                        high_info_layer=self.hi_gate_high_info_layer,
                    )

            # 2. 按任务类型选取特征、加噪、projection
            if vision_embeds is not None:
                if image_generate_mask is None:
                    if total_img_und_mask is not None and total_img_und_mask.numel() > 0:
                        # 混合模式 (und + gen): gen = 非 und 的位置
                        image_generate_mask = ~total_img_und_mask
                    else:
                        image_generate_mask = torch.empty(0, dtype=torch.bool, device=input_ids.device)

                if image_understand_mask is None:
                    image_understand_mask = torch.empty(0, dtype=torch.bool, device=input_ids.device)

                vision_embeds, _prep_x0 = self._prepare_vision_embeds(
                    merged_vision_embeds=merged_vision_embeds,
                    image_generate_mask=image_generate_mask,
                    image_understand_mask=image_understand_mask,
                    total_img_und_mask=total_img_und_mask,
                )
                if _prep_x0 is not None:
                    image_x0 = _prep_x0

            combined_embeddings = self.language_model.embedding(
                input_ids=input_ids,
                position_ids=None,  # NOTE: disable
            ).clone()  # [text_seq_len, b, h_language]

            # 将 <time> token 的 embedding 替换为时间步编码
            if timesteps_samples is not None and self.pre_process:
                time_mask = input_ids == self.time_token_id  # [B, SeqLen]
                if time_mask.any():
                    # timesteps: [num_images], time_mask 中 True 的数量通常 == num_images
                    time_token_emb = self.time_token(timesteps_samples)  # [num_images, lm_hidden]
                    # 边界情况：truncation 导致某个样本的 <time> token 保留但图像 token 被截掉，
                    # 此时 time_mask.sum() > timesteps_samples.shape[0]，取二者最小值对齐
                    num_time_in_seq = int(time_mask.sum().item())
                    num_time_emb = time_token_emb.shape[0]
                    if num_time_in_seq != num_time_emb:
                        # 只替换有对应时间步的前 N 个 <time> token，多余的保留原始 embedding
                        count = min(num_time_in_seq, num_time_emb)
                        time_positions = time_mask.nonzero(as_tuple=False)[:count]  # [count, 2]
                        combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()
                        combined_embeddings[time_positions[:, 0], time_positions[:, 1]] = \
                            time_token_emb[:count].to(combined_embeddings.dtype)
                        combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()
                    else:
                        # combined_embeddings 是 [SeqLen, B, Hidden]，需要转为 [B, SeqLen, Hidden] 来索引
                        combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()
                        combined_embeddings[time_mask] = time_token_emb.to(combined_embeddings.dtype)
                        combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()

            if vision_embeds is not None:
                # This model only passes ``pixel_values`` to the vision tower;
                # every returned embedding is therefore an image embedding.
                # The previous implementation inferred a video boundary from
                # ``image_mask.sum()``.  That was unsafe: a truncated/malformed
                # sequence made the tail of image embeddings look like video.
                image_token_count = (
                    int(image_mask.sum().item()) if image_mask is not None else 0
                )
                if image_token_count != vision_embeds.shape[0]:
                    grid_tokens = None
                    if vision_grid_thw is not None:
                        merge = int(getattr(self.vision_model, "spatial_merge_size", 1))
                        grid = vision_grid_thw.reshape(-1, 3)
                        grid_tokens = int(
                            (
                                grid[:, 0]
                                * (grid[:, 1] // merge)
                                * (grid[:, 2] // merge)
                            ).sum().item()
                        )
                    raise RuntimeError(
                        "Image token/vision embedding count mismatch: "
                        f"image_mask={image_token_count}, "
                        f"vision_embeds={vision_embeds.shape[0]}, "
                        f"grid_tokens={grid_tokens}. "
                        "This usually means the text sequence was truncated while "
                        "the corresponding pixel_values were kept; reject the sample "
                        "or keep its complete vision block."
                    )

                if image_token_count > 0:
                    image_embeds = vision_embeds
                    combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()
                    combined_embeddings[image_mask] = image_embeds
                    combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()

            if self.config.sequence_parallel:
                combined_embeddings = tensor_parallel.scatter_to_sequence_parallel_region(combined_embeddings)
                combined_embeddings = combined_embeddings.contiguous()
        else:
            combined_embeddings = None

        # 4. 过主干语言网络
        # 注意: cheers 模式不使用 deepstack 特征 (任何任务都不注入), 故 deepstack_visual_embeds=None,
        # visual_pos_masks 仅在注入 deepstack 时才被 LM 使用, 这里同样传 None。
        lm_output = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            decoder_input=combined_embeddings,
            labels=labels,
            inference_params=inference_params,
            packed_seq_params=packed_seq_params,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
            extra_block_kwargs=extra_block_kwargs,
        )

        # 如果不是最后一张卡，直接把中间状态抛给下一张卡
        if not self.post_process:
            return lm_output

        text_loss = lm_output

        # PP 支持: last stage 重建 image_x0
        if not self.pre_process:
            if (
                image_mask is not None
                and image_mask.any()
                and total_img_und_mask is not None
                and (~total_img_und_mask).any()
            ):
                # ViT 模式下有生成任务但 PP > 1，ViT 特征无法跨 stage 传递
                raise RuntimeError(
                    "PP > 1 with ViT-mode image generation is not supported. "
                    "ViT features (image_x0) are only available on stage 0 and cannot be "
                    "transferred to the last stage."
                )
            else:
                image_x0 = None

        image_pred = None
        assert self._captured_hidden_states is not None
        hidden_states = self._captured_hidden_states
        # SP 模式下 hook 截获的 hidden_states 是 scattered 的 [seq_len/TP, B, H]，
        # 需要 all-gather 恢复完整 sequence 才能用 image_mask 索引。
        if self.config.sequence_parallel:
            hidden_states = tensor_parallel.gather_from_sequence_parallel_region(
                hidden_states, tensor_parallel_output_grad=False
            )

        image_target = None
        if image_x0 is not None and image_mask is not None:
            # Megatron 默认形状通常是 [Seq_Len, Batch, Hidden_Size]
            # 为了用 image_mask (形状为 [Batch, Seq_Len]) 进行 boolean 切片，我们需要 transpose
            if hidden_states.shape[0] != image_mask.shape[0]:
                hidden_states = hidden_states.transpose(0, 1).contiguous()

            # === Cheers 两级 DiT head ===
            img_hidden_states = hidden_states[image_mask][image_generate_mask]
            # img_hidden_states = self.vision_output_layernorm(img_hidden_states)
            patch_embed_features = self._cheers_patch_embed_features
            cheers_grid_thw = image_grid_thw
            # time_emb (low, high) 默认 full-raw；混合 batch 时过滤为 gen-only
            _gen_time_emb_use = self._gen_time_emb

            # 混合 batch: 过滤 patch_embed_features 和 grid_thw 为 gen-only
            if (image_generate_mask is not None
                    and not image_generate_mask.all()):
                _spatial_merge_size = 2
                _raw_sizes = (
                    cheers_grid_thw[:, 0]
                    * cheers_grid_thw[:, 1]
                    * cheers_grid_thw[:, 2]
                )
                _merged_sizes = _raw_sizes // (_spatial_merge_size ** 2)
                _seg_ids = torch.arange(
                    len(_merged_sizes), device=img_hidden_states.device
                ).repeat_interleave(_merged_sizes)
                _img_gen_flags = torch.zeros(
                    len(_merged_sizes), dtype=torch.float32,
                    device=img_hidden_states.device,
                )
                _img_gen_flags.scatter_add_(
                    0, _seg_ids, image_generate_mask.float()
                )
                _img_gen_flags = _img_gen_flags.bool()
                _raw_gen_mask = _img_gen_flags.repeat_interleave(_raw_sizes)
                patch_embed_features = patch_embed_features[_raw_gen_mask]
                cheers_grid_thw = cheers_grid_thw[_img_gen_flags]
                # _gen_time_emb (low, high) 是 full-raw，过滤为 gen-only raw
                if self._gen_time_emb is not None:
                    _gen_time_emb_use = (
                        self._gen_time_emb[0][_raw_gen_mask],
                        self._gen_time_emb[1][_raw_gen_mask],
                    )

            # 计算 2D position ids
            image_sizes = cheers_grid_thw[:, 1] * cheers_grid_thw[:, 2]
            compressed_sizes = image_sizes // 4
            _heights = cheers_grid_thw[:, 1]
            _widths = cheers_grid_thw[:, 2]
            _c_heights = _heights // 2
            _c_widths = _widths // 2
            _device = img_hidden_states.device

            # 原始分辨率 position ids
            _img_idx_full = torch.arange(
                len(image_sizes), device=_device
            ).repeat_interleave(image_sizes)
            _cumsum_full = torch.cat([
                torch.zeros(1, device=_device, dtype=image_sizes.dtype),
                image_sizes.cumsum(0)[:-1],
            ])
            _local_pos = (
                torch.arange(image_sizes.sum(), device=_device)
                - _cumsum_full[_img_idx_full]
            )
            _w_per_token = _widths[_img_idx_full]
            h_ids_list = _local_pos // _w_per_token
            w_ids_list = _local_pos % _w_per_token

            # compressed 分辨率 position ids
            _img_idx_comp = torch.arange(
                len(compressed_sizes), device=_device
            ).repeat_interleave(compressed_sizes)
            _cumsum_comp = torch.cat([
                torch.zeros(1, device=_device, dtype=compressed_sizes.dtype),
                compressed_sizes.cumsum(0)[:-1],
            ])
            _local_pos_comp = (
                torch.arange(compressed_sizes.sum(), device=_device)
                - _cumsum_comp[_img_idx_comp]
            )
            _cw_per_token = _c_widths[_img_idx_comp]
            compressed_h_ids = _local_pos_comp // _cw_per_token
            compressed_w_ids = _local_pos_comp % _cw_per_token
            cur_2d_position_ids = (compressed_h_ids, compressed_w_ids)

            # time embedding: 每张图的 compressed token 共享该图的 time_emb
            _per_img_time_emb = _gen_time_emb_use[0][_cumsum_full]
            compressed_gen_time_emb = _per_img_time_emb[_img_idx_comp]

            # Stage 1: diffusion_head_low (LLM dim → compressed → vit_dim*4)
            img_hidden_states = self.diffusion_head_low(
                img_hidden_states,
                compressed_gen_time_emb,
                cur_2d_position_ids,
                max_seqlen=(max_image_gen_seq_len // 4 + 1)
                if max_image_gen_seq_len > 0 else None,
            )

            # Unmerge: compressed [h/2*w/2, dim] → raw [h*w, dim//4]
            dim = img_hidden_states.shape[-1]
            _unique_shapes = cheers_grid_thw[:, 1:3].unique(dim=0)
            if len(_unique_shapes) == 1:
                _h_hat = _unique_shapes[0, 0].item() // 2
                _w_hat = _unique_shapes[0, 1].item() // 2
                _h_orig = _unique_shapes[0, 0].item()
                _w_orig = _unique_shapes[0, 1].item()
                _n_imgs = cheers_grid_thw.shape[0]
                img_hidden_states = img_hidden_states.reshape(
                    _n_imgs, _h_hat, _w_hat, dim // 4, 2, 2
                )
                img_hidden_states = img_hidden_states.permute(0, 1, 4, 2, 5, 3)
                img_hidden_states = img_hidden_states.reshape(
                    _n_imgs * _h_orig * _w_orig, dim // 4
                )
            else:
                img_hidden_splits = img_hidden_states.split(
                    compressed_sizes.tolist(), dim=0
                )
                unmerged_list = []
                for i, img_hidden in enumerate(img_hidden_splits):
                    _h_hat = cheers_grid_thw[i, 1].item() // 2
                    _w_hat = cheers_grid_thw[i, 2].item() // 2
                    _h_orig = cheers_grid_thw[i, 1].item()
                    _w_orig = cheers_grid_thw[i, 2].item()
                    img_hidden = img_hidden.reshape(
                        _h_hat, _w_hat, dim // 4, 2, 2
                    )
                    img_hidden = img_hidden.permute(0, 3, 1, 4, 2)
                    img_hidden = img_hidden.reshape(
                        _h_orig * _w_orig, dim // 4
                    )
                    unmerged_list.append(img_hidden)
                img_hidden_states = torch.cat(unmerged_list, dim=0)

            # HiGate: fuse with patch_embed_features (raster order)
            patch_embed_features = self._un_merge_block_all(
                patch_embed_features, cheers_grid_thw
            )
            _hi_gate_monitor = hi_gate_monitor
            if _hi_gate_monitor is None:
                _hi_gate_monitor = get_hi_gate_monitor()
            elif _hi_gate_monitor is False:
                _hi_gate_monitor = None
            _monitor_timesteps = timesteps_samples
            if _monitor_timesteps is not None and len(_monitor_timesteps) != len(image_sizes):
                _monitor_timesteps = _monitor_timesteps[_img_gen_flags]
            img_hidden_states = self.cheers_hi_gate(
                img_hidden_states,
                patch_embed_features,
                keep_mask=self._sample_hi_gate_keep_mask(image_sizes),
                monitor=_hi_gate_monitor if (_hi_gate_monitor is not None and _hi_gate_monitor.enabled) else None,
                monitor_metadata={
                    "timesteps": _monitor_timesteps,
                    "token_splits": image_sizes.tolist(),
                },
            )

            # Stage 2: diffusion_head_high (vit_dim → 3*16*16 pixel patches)
            cur_2d_position_ids = (h_ids_list, w_ids_list)
            img_hidden_states = self.diffusion_head_high(
                img_hidden_states,
                _gen_time_emb_use[1],
                cur_2d_position_ids,
                max_seqlen=(max_image_gen_seq_len + 1)
                if max_image_gen_seq_len > 0 else None,
            )
            if self.diffusion_head_high_post is not None:
                img_hidden_states = self.diffusion_head_high_post(
                    img_hidden_states,
                    cur_2d_position_ids,
                    max_seqlen=max_image_gen_seq_len
                    if max_image_gen_seq_len > 0 else None,
                )
            image_pred = img_hidden_states

            # Cheers x0-prediction: model 直接预测 x0，target 即为 clean x0
            self._captured_hidden_states = None
            # image_x0 是 full (all images)，混合 batch 时需过滤为 gen-only
            if (image_generate_mask is not None
                    and not image_generate_mask.all()):
                _raw_gen_mask_x0 = _img_gen_flags.repeat_interleave(
                    _raw_sizes
                )
                image_x0 = image_x0[_raw_gen_mask_x0]
            if image_x0.shape != image_pred.shape:
                raise ValueError(
                    f"Diffusion target shape {tuple(image_x0.shape)} does not match "
                    f"prediction shape {tuple(image_pred.shape)}"
                )
            image_target = image_x0.to(dtype=image_pred.dtype)

        self._captured_hidden_states = None
        if hasattr(self, '_cheers_patch_embed_features'):
            self._cheers_patch_embed_features = None

        return {
            "text_loss": text_loss,
            "image_pred": image_pred,
            "image_target": image_target,
            "timesteps_packed": timesteps,
        }
