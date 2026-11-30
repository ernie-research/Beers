"""DiT diffusion heads (replicated across tensor-parallel ranks)."""

import contextlib
import math
import torch
import torch.nn as nn
from typing import Tuple, Optional

from megatron.core import parallel_state as mpu
from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory
from megatron.core.transformer.mlp import apply_swiglu_sharded_factory

from transformers.cache_utils import Cache

# Fused RMSNorm (TransformerEngine)
try:
    from transformer_engine.pytorch import RMSNorm as _TERMSNorm
    FUSED_RMSNORM_AVAILABLE = True
except ImportError:
    FUSED_RMSNORM_AVAILABLE = False

# 动态检测可用的注意力实现方式
try:
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    FLASH_ATTN_AVAILABLE = True
    FLASH_ATTN_VERSION = "flash_attention_2"
except ImportError:
    FLASH_ATTN_AVAILABLE = False
    FLASH_ATTN_VERSION = None

# Fused RoPE kernel (flash_attn)
try:
    from flash_attn.layers.rotary import apply_rotary_emb as _fused_apply_rotary_emb
    FUSED_ROPE_AVAILABLE = True
except ImportError:
    FUSED_ROPE_AVAILABLE = False

try:
    import torch
    if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
        SDPA_AVAILABLE = True
    else:
        SDPA_AVAILABLE = False
except (ImportError, AttributeError):
    SDPA_AVAILABLE = False

# 自动选择最快的可用实现
if FLASH_ATTN_AVAILABLE:
    ViT_Attention_type = "flash_attention_2"
elif SDPA_AVAILABLE:
    ViT_Attention_type = "sdpa"
else:
    ViT_Attention_type = "eager"


# ============ 辅助函数 ============

QKV_CHECKPOINT_LAYOUT_KEY = "transfusion_qkv_layout"
QKV_CHECKPOINT_LAYOUT_COMPONENT_HEAD_V1 = "component_head_v1"
MLP_CHECKPOINT_LAYOUT_KEY = "transfusion_mlp_layout"
MLP_CHECKPOINT_LAYOUT_GATE_UP_V1 = "gate_up_v1"
# DiT attention q/k RMSNorm. Checkpoints saved with ``diffusion_head_qk_norm``
# carry this marker; checkpoints without it have no q_norm/k_norm tensors, so
# those parameters keep their ones initialization when such a checkpoint is
# loaded into a QK-norm model.
DIT_QK_NORM_CHECKPOINT_KEY = "transfusion_dit_qk_norm"
DIT_QK_NORM_CHECKPOINT_PER_HEAD_RMSNORM_V1 = "per_head_rmsnorm_v1"


# ============ DiT heads are not tensor parallel ============
#
# The DiT heads (UMMGenProjectorMegatron / PostProjectionTransformerMegatron)
# are replicated on every TP rank instead of being sharded. Their inputs are
# full on every rank (the LLM output is gathered with
# ``tensor_parallel_output_grad=False``), so all replicas compute identical
# outputs and, up to non-deterministic kernels (flash-attn backward), identical
# gradients. Megatron treats these parameters like replicated LayerNorm
# weights: they carry no ``tensor_model_parallel`` attribute, are counted once
# in the grad norm, and are saved by TP rank 0 only (replica_id carries the TP
# rank). ``mark_tp_replicated`` additionally averages their gradients across TP
# in finalize_model_grads so the replicas can never drift apart.

class DenseLinear(nn.Module):
    """Unsharded linear layer with the ``(output, bias)`` API of Megatron linears."""

    def __init__(self, input_size, output_size, bias, init_method, config=None):
        super().__init__()
        dtype = getattr(config, "params_dtype", torch.float32)
        on_cpu = config is None or getattr(config, "use_cpu_initialization", False)
        device = "cpu" if on_cpu or not torch.cuda.is_available() else torch.cuda.current_device()
        self.weight = nn.Parameter(
            torch.empty(output_size, input_size, device=device, dtype=dtype)
        )
        self.bias = (
            nn.Parameter(torch.zeros(output_size, device=device, dtype=dtype))
            if bias else None
        )
        if config is None or getattr(config, "perform_initialization", True):
            with torch.no_grad():
                init_method(self.weight)
        # Same empty _extra_state as Megatron's parallel linears, so checkpoint
        # key sets are unchanged and older plain state dicts still load.
        self._register_load_state_dict_pre_hook(
            lambda state_dict, prefix, *args, **kwargs: state_dict.setdefault(
                f"{prefix}_extra_state"
            )
        )

    def forward(self, x):
        return nn.functional.linear(x, self.weight, self.bias), None

    def set_extra_state(self, state):
        """Extra state is ignored."""

    def get_extra_state(self):
        return None


def replicated_sharded_state_dict(module, prefix, sharded_offsets=(), metadata=None):
    """Checkpoint a leaf module as one tensor replicated across TP and DP.

    At TP=1 this yields exactly what the previous ColumnParallelLinear /
    RowParallelLinear produced, so existing checkpoints and optimizer states
    load unchanged; at TP>1 only TP rank 0 writes the tensor.
    """
    from megatron.core.transformer.utils import (
        ensure_metadata_has_dp_cp_group,
        make_sharded_tensors_for_checkpoint,
    )

    metadata = ensure_metadata_has_dp_cp_group(metadata)
    return make_sharded_tensors_for_checkpoint(
        module.state_dict(prefix="", keep_vars=True),
        prefix,
        None,
        sharded_offsets,
        tp_group=mpu.get_tensor_model_parallel_group(),
        dp_cp_group=metadata["dp_cp_group"],
    )


def mark_tp_replicated(module):
    """Average this module's gradients across TP ranks (no-op at TP=1)."""
    for param in module.parameters():
        param.average_gradients_across_tp_domain = True


@contextlib.contextmanager
def replicated_init_rng(offset=0):
    """Give every TP rank the same init stream for replicated DiT-head weights."""
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        # Megatron seeds the default generators identically across TP ranks
        # of a pipeline stage, so initial_seed() is TP-invariant.
        torch.manual_seed(torch.initial_seed() + offset)
        yield

def _apply_qkv_sharded_factory(
    original_sh_ten,
    sharded_offsets,
    q_rows_per_partition,
    kv_rows_per_partition,
    num_query_groups_per_partition,
):
    """Store local [Q, K, V] using canonical global Q-then-K-then-V order."""
    shard_axis = 0
    prepend_axis_num = len(sharded_offsets)
    original_shape = tuple(original_sh_ten.local_shape)
    local_rows = q_rows_per_partition + 2 * kv_rows_per_partition
    if original_shape[shard_axis] != local_rows:
        raise ValueError(
            "Unexpected local QKV checkpoint shape: "
            f"shape={original_shape}, expected_rows={local_rows}"
        )
    if kv_rows_per_partition % num_query_groups_per_partition != 0:
        raise ValueError(
            "KV rows must divide evenly across local query groups: "
            f"kv_rows={kv_rows_per_partition}, groups={num_query_groups_per_partition}"
        )
    head_dim = kv_rows_per_partition // num_query_groups_per_partition
    if q_rows_per_partition % head_dim != 0:
        raise ValueError(
            "Q rows must divide evenly into attention heads: "
            f"q_rows={q_rows_per_partition}, head_dim={head_dim}"
        )

    q_heads_per_partition = q_rows_per_partition // head_dim
    kv_heads_per_partition = num_query_groups_per_partition
    row_numel = math.prod(original_shape[1:])
    original_numel = math.prod(original_shape)

    global_offset = original_sh_ten.global_offset[shard_axis + prepend_axis_num]
    if global_offset % local_rows != 0:
        raise ValueError(
            "QKV TP shard offset is not aligned to its local row count: "
            f"offset={global_offset}, local_rows={local_rows}"
        )
    tp_rank_offset = global_offset // local_rows
    tp_fragments = original_sh_ten.axis_fragmentations[
        shard_axis + prepend_axis_num
    ]
    global_q_heads = tp_fragments * q_heads_per_partition
    global_kv_heads = tp_fragments * kv_heads_per_partition
    global_heads = global_q_heads + 2 * global_kv_heads
    head_shape = (head_dim, *original_shape[1:])

    # One head is the common checkpoint shard unit, which supports unequal Q/KV
    # head counts while retaining the TP=1 [all Q, all K, all V] layout.
    segments = []
    component_specs = (
        (0, q_heads_per_partition, 0),
        (q_rows_per_partition, kv_heads_per_partition, global_q_heads),
        (
            q_rows_per_partition + kv_rows_per_partition,
            kv_heads_per_partition,
            global_q_heads + global_kv_heads,
        ),
    )
    for component_base, local_heads, global_component_base in component_specs:
        for local_head in range(local_heads):
            source_start = (component_base + local_head * head_dim) * row_numel
            segment_numel = head_dim * row_numel
            global_head = (
                global_component_base + tp_rank_offset * local_heads + local_head
            )
            segments.append(
                (source_start, segment_numel, global_head)
            )

    @torch.no_grad()
    def sh_ten_build_fn(key, tensor, replica_id, flattened_range):
        flat_tensor = tensor.reshape(-1)
        result = []

        # Model weights are regular N-D tensors. Keep each head N-D as well so
        # checkpoints written before this factory existed can be loaded without
        # nd_reformulated_orig_global_shape metadata. Optimizer states may pass
        # only a flattened slice; those still require flattened shards.
        if flattened_range is None:
            for source_start, segment_numel, global_head in segments:
                source_stop = source_start + segment_numel
                head_tensor = flat_tensor[source_start:source_stop].reshape(head_shape)
                result.append(
                    ShardedTensor.from_rank_offsets(
                        key,
                        head_tensor,
                        *sharded_offsets,
                        (
                            shard_axis + prepend_axis_num,
                            global_head,
                            global_heads,
                        ),
                        replica_id=replica_id,
                        prepend_axis_num=prepend_axis_num,
                    )
                )

            if sum(item.data.numel() for item in result) != flat_tensor.numel():
                raise RuntimeError(
                    "QKV checkpoint factory did not cover the complete local tensor: "
                    f"covered={sum(item.data.numel() for item in result)}, "
                    f"available={flat_tensor.numel()}"
                )
            return result

        source_range = flattened_range
        for source_start, segment_numel, global_head in segments:
            source_stop = source_start + segment_numel
            overlap_start = max(source_start, source_range.start)
            overlap_stop = min(source_stop, source_range.stop)
            if overlap_start >= overlap_stop:
                continue

            data_start = overlap_start - source_range.start
            data_stop = overlap_stop - source_range.start
            head_overlap_start = overlap_start - source_start
            head_overlap_stop = overlap_stop - source_start
            result.append(
                ShardedTensor.from_rank_offsets_flat(
                    key,
                    flat_tensor[data_start:data_stop],
                    head_shape,
                    *sharded_offsets,
                    (
                        shard_axis + prepend_axis_num,
                        global_head,
                        global_heads,
                    ),
                    replica_id=replica_id,
                    prepend_axis_num=prepend_axis_num,
                    flattened_range=slice(
                        head_overlap_start, head_overlap_stop
                    ),
                )
            )

        if sum(item.data.numel() for item in result) != flat_tensor.numel():
            raise RuntimeError(
                "QKV checkpoint factory did not cover the complete local tensor: "
                f"covered={sum(item.data.numel() for item in result)}, "
                f"available={flat_tensor.numel()}"
            )
        return result

    @torch.no_grad()
    def sh_ten_merge_fn(sub_state_dict):
        # The builder creates slices of the source tensor under no_grad.  The
        # checkpoint loader may update their shared storage in-place before
        # this callback runs; keeping the merge in no_grad avoids PyTorch's
        # strict no-grad-view/autograd alias check (PyTorch >= 2.9).
        merged = torch.cat(sub_state_dict)
        if original_sh_ten.flattened_range is None:
            return merged.reshape(original_shape)
        return merged

    return ShardedTensorFactory(
        original_sh_ten.key,
        original_sh_ten.data,
        sh_ten_build_fn,
        sh_ten_merge_fn,
        original_sh_ten.replica_id,
        flattened_range=original_sh_ten.flattened_range,
    )

def rotate_half(x):
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Apply rotary position embeddings to query and key tensors.

    优先使用 flash_attn 的 fused triton kernel（零额外显存），
    回退到标准 PyTorch 实现。

    q, k: [1, num_heads, N, head_dim] 或 [batch, num_heads, seq_len, head_dim]
    cos, sin: [N, rotary_dim] 或 [batch, seq_len, rotary_dim]
    """
    if FUSED_ROPE_AVAILABLE:
        # flash_attn apply_rotary_emb 期望:
        #   x: (batch, seqlen, nheads, headdim) 或 (total_seqlen, nheads, headdim)
        #   cos, sin: (seqlen, rotary_dim/2)
        # 当前 q/k: [batch, nheads, seqlen, headdim]，cos/sin: [N, head_dim]
        # cos/sin 是 cat([freqs, freqs]) 得到的，取前半即为原始 freqs
        cos_half = cos[..., :cos.shape[-1] // 2]  # [N, head_dim//2]
        sin_half = sin[..., :sin.shape[-1] // 2]

        # 转为 (batch, seqlen, nheads, headdim) 格式
        q_rope = q.transpose(1, 2)
        k_rope = k.transpose(1, 2)

        q_embed = _fused_apply_rotary_emb(q_rope, cos_half, sin_half, interleaved=False, inplace=False)
        k_embed = _fused_apply_rotary_emb(k_rope, cos_half, sin_half, interleaved=False, inplace=False)

        return q_embed.transpose(1, 2), k_embed.transpose(1, 2)
    else:
        # 回退：标准 RoPE 实现
        if cos.dim() == 2 and q.dim() == 4:
            cos = cos.unsqueeze(0).unsqueeze(1)
            sin = sin.unsqueeze(0).unsqueeze(1)
        elif cos.dim() == 2:
            cos = cos.unsqueeze(unsqueeze_dim)
            sin = sin.unsqueeze(unsqueeze_dim)

        rotary_dim = cos.shape[-1]
        if rotary_dim > q.shape[-1] or rotary_dim > k.shape[-1]:
            raise ValueError(
                "RoPE dimension exceeds attention head dimension: "
                f"rotary_dim={rotary_dim}, q={q.shape[-1]}, k={k.shape[-1]}"
            )
        q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        q_rot = (q_rot * cos) + (rotate_half(q_rot) * sin)
        k_rot = (k_rot * cos) + (rotate_half(k_rot) * sin)
        q_embed = torch.cat((q_rot, q_pass), dim=-1)
        k_embed = torch.cat((k_rot, k_pass), dim=-1)
        return q_embed, k_embed


# ============ DiTAttentionMegatron ============

class DiTAttentionMegatron(nn.Module):
    """DiT Attention (replicated on every TP rank; see DenseLinear)."""

    def __init__(
        self,
        hidden_size,
        layer_idx,
        num_attention_heads=32,
        num_key_value_heads=8,
        attention_dropout=0.0,
        attn_implementation='sdpa',
        config=None,
        qk_norm=False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.qk_norm = bool(qk_norm)
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads

        # 添加一个默认的 config 对象以兼容 flash_attention
        class DefaultConfig:
            """Default attention configuration for DiT attention."""
            _attn_implementation = "sdpa"  # CPU 环境下使用 sdpa
        self.config = DefaultConfig()

        self.head_dim = hidden_size // num_attention_heads
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = attention_dropout
        self.attn_implementation = attn_implementation
        self.is_causal = False

        self._megatron_config = config

        # Fused QKV: 单次 GEMM 输出 q + k + v，减少 kernel launch 和显存读取
        qkv_output_size = (num_attention_heads + 2 * num_key_value_heads) * self.head_dim
        self.qkv_proj = DenseLinear(
            hidden_size,
            qkv_output_size,
            bias=False,
            # Keep only the output projection at zero. Zeroing both QKV and
            # output projections makes the attention branch permanently frozen.
            init_method=nn.init.xavier_uniform_,
            config=config,
        )
        self.o_proj = DenseLinear(
            num_attention_heads * self.head_dim,
            hidden_size,
            bias=False,
            init_method=nn.init.zeros_,
            config=config,
        )
        # Per-head RMSNorm over head_dim, shared by all heads (Qwen3 style).
        if self.qk_norm:
            self.q_norm = RMSNormMegatron(self.head_dim, eps=1e-6)
            self.k_norm = RMSNormMegatron(self.head_dim, eps=1e-6)

    def _qk_norm_in_checkpoint(self, metadata):
        return self.qk_norm and (metadata or {}).get(
            DIT_QK_NORM_CHECKPOINT_KEY
        ) == DIT_QK_NORM_CHECKPOINT_PER_HEAD_RMSNORM_V1

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Store QKV in the canonical Q-then-K-then-V head layout."""
        sharded_state = replicated_sharded_state_dict(
            self.qkv_proj, f"{prefix}qkv_proj.", sharded_offsets, metadata
        )
        qkv_layout = (metadata or {}).get(QKV_CHECKPOINT_LAYOUT_KEY)
        if qkv_layout == QKV_CHECKPOINT_LAYOUT_COMPONENT_HEAD_V1:
            weight_key = f"{prefix}qkv_proj.weight"
            sharded_state[weight_key] = _apply_qkv_sharded_factory(
                sharded_state[weight_key],
                sharded_offsets,
                self.num_attention_heads * self.head_dim,
                self.num_key_value_heads * self.head_dim,
                self.num_key_value_heads,
            )
        elif qkv_layout is not None:
            raise ValueError(
                f"Unsupported Transfusion QKV checkpoint layout: {qkv_layout!r}"
            )
        # Marker-free checkpoints were written by TP=1 jobs, whose
        # TP-contiguous layout is already the full [Q, K, V] tensor.
        sharded_state.update(
            replicated_sharded_state_dict(
                self.o_proj, f"{prefix}o_proj.", sharded_offsets, metadata
            )
        )
        if self._qk_norm_in_checkpoint(metadata):
            for name in ("q_norm", "k_norm"):
                sharded_state.update(
                    replicated_sharded_state_dict(
                        getattr(self, name), f"{prefix}{name}.",
                        sharded_offsets, metadata,
                    )
                )
        return sharded_state

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        """Forward pass for DiT attention."""
        # 提取 packing 模式所需的 cu_seqlens（由 UMMGenProjectorMegatron 预计算传入）
        cu_seqlens = kwargs.pop("cu_seqlens", None)
        max_seqlen = kwargs.pop("max_seqlen", None)

        # 支持 packing: [N, hidden_size] 或 [batch, seq_len, hidden_size]
        packing_mode = hidden_states.dim() == 2
        if packing_mode:
            N = hidden_states.shape[0]
            hidden_states_3d = hidden_states.unsqueeze(0)  # [1, N, hidden_size]
        else:
            hidden_states_3d = hidden_states

        input_shape = hidden_states_3d.shape[:-1]

        # Fused QKV: 单次 GEMM，再 split
        qkv, _ = self.qkv_proj(hidden_states_3d)
        q_size = self.num_attention_heads * self.head_dim
        kv_size = self.num_key_value_heads * self.head_dim
        query_states, key_states, value_states = qkv.split([q_size, kv_size, kv_size], dim=-1)

        # 重塑为多头格式
        query_states = query_states.view(
            *input_shape, self.num_attention_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            *input_shape, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            *input_shape, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        # QK-norm before RoPE. The split views are strided inside the fused
        # qkv buffer, so make them contiguous for the fused TE kernel.
        if self.qk_norm:
            query_states = self.q_norm(query_states.contiguous())
            key_states = self.k_norm(key_states.contiguous())

        # RoPE
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        # KV Cache
        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # 注意力计算
        q = query_states.squeeze(0).transpose(0, 1)  # [1, heads, N, dim] -> [N, heads, dim]
        k = key_states.squeeze(0).transpose(0, 1)
        v = value_states.squeeze(0).transpose(0, 1)

        attn_output = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=0.0 if not self.training else self.attention_dropout,
            causal=False,
        )  # [N, num_heads, head_dim]

        # 重塑并投影
        attn_output = attn_output.reshape(N, -1)  # [N, num_heads * head_dim]
        attn_output, _ = self.o_proj(attn_output)
        return attn_output, None


# ============ RMSNormMegatron ============

class RMSNormMegatron(nn.Module):
    """RMSNorm - 优先使用 TransformerEngine fused kernel"""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.variance_epsilon = eps
        if FUSED_RMSNORM_AVAILABLE:
            # TE 模块自身持有权重 (_te_norm.weight)，作为唯一 owner。
            # 不再 alias 到 self.weight，否则 state_dict 里会出现 `weight` 和
            # `_te_norm.weight` 两个指向同一张量的 key（保存时冗余 / 校验隐患）。
            self._te_norm = _TERMSNorm(hidden_size, eps=eps)
        else:
            self._te_norm = None
            self.weight = nn.Parameter(torch.ones(hidden_size))

    @property
    def weight(self):
        """兼容外部按 `.weight` 访问；TE 模式下唯一权重即 _te_norm.weight。

        回退分支 (_te_norm is None) __init__ 会直接注册 self.weight
        (nn.Parameter)，property 抛出 AttributeError 后会回退到
        nn.Module.__getattr__ 从 _parameters 里取到该参数。
        """
        te_norm = getattr(self, "_te_norm", None)
        if te_norm is not None:
            return te_norm.weight
        raise AttributeError("weight")

    def forward(self, hidden_states):
        """Apply RMSNorm to input tensor."""
        if self._te_norm is not None:
            return self._te_norm(hidden_states)
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


# ============ MLPMegatron ============

class MLPMegatron(nn.Module):
    """DiT MLP (fused gate+up 单次 GEMM; replicated on every TP rank)"""

    def __init__(self, hidden_size, intermediate_size, config=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        # Fused gate+up: 单次 GEMM 输出 2 * intermediate_size，再 chunk
        self.gate_up_proj = DenseLinear(
            self.hidden_size,
            2 * intermediate_size,
            bias=False,
            init_method=nn.init.xavier_uniform_,
            config=config,
        )
        self.down_proj = DenseLinear(
            intermediate_size,
            self.hidden_size,
            bias=False,
            init_method=nn.init.xavier_uniform_,
            config=config,
        )

        self.act_fn = nn.SiLU()

    def forward(self, x):
        """Forward pass for MLP layer."""
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        down, _ = self.down_proj(self.act_fn(gate) * up)
        return down

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Store gate and up halves in the canonical [all gate, all up] layout."""
        sharded_state = replicated_sharded_state_dict(
            self.gate_up_proj, f"{prefix}gate_up_proj.", sharded_offsets, metadata
        )
        checkpoint_metadata = metadata or {}
        mlp_layout = checkpoint_metadata.get(MLP_CHECKPOINT_LAYOUT_KEY)
        if mlp_layout is None and checkpoint_metadata.get(
            QKV_CHECKPOINT_LAYOUT_KEY
        ) == QKV_CHECKPOINT_LAYOUT_COMPONENT_HEAD_V1:
            # Transitional checkpoints saved after QKV versioning but before a
            # dedicated MLP marker already used the canonical gate/up factory.
            mlp_layout = MLP_CHECKPOINT_LAYOUT_GATE_UP_V1
        if mlp_layout == MLP_CHECKPOINT_LAYOUT_GATE_UP_V1:
            weight_key = f"{prefix}gate_up_proj.weight"
            sharded_state[weight_key] = apply_swiglu_sharded_factory(
                sharded_state[weight_key],
                sharded_offsets,
                checkpoint_metadata.get("singleton_local_shards", False),
            )
        elif mlp_layout is not None:
            raise ValueError(
                f"Unsupported Transfusion MLP checkpoint layout: {mlp_layout!r}"
            )
        # Marker-free checkpoints were written by TP=1 jobs, whose layout is
        # already the full tensor. This also avoids leaving a factory merge
        # template for post-projection weights absent from an old checkpoint.
        sharded_state.update(
            replicated_sharded_state_dict(
                self.down_proj, f"{prefix}down_proj.", sharded_offsets, metadata
            )
        )
        return sharded_state


# ============ FinalLayerMegatron ============

class FinalLayerMegatron(nn.Module):
    """最终输出层: RMSNorm + linear projection (time token 模式不再使用 AdaLN)"""

    def __init__(self, hidden_size, patch_size, out_channels, config=None,
                 final_conv_type="none", adaln_dim=256, zero_init=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.patch_size = patch_size
        self.out_channels = out_channels

        output_dim = patch_size * patch_size * out_channels

        # Bias is zero-initialized by DenseLinear.
        self.linear = DenseLinear(
            hidden_size,
            output_dim,
            bias=True,
            init_method=nn.init.zeros_ if zero_init else nn.init.xavier_uniform_,
            config=config,
        )

        self.norm_final = RMSNormMegatron(hidden_size)

    def forward(self, x, position_ids=None):
        """
        Args:
            x: [N, hidden_size] packing 模式 (已剥掉 time token)
            position_ids: 保留兼容，未使用
        """
        x = self.norm_final(x)
        x, _ = self.linear(x)  # [N, patch_size * patch_size * out_channels]
        return x


# ============ ModulatedAttentionBlockMegatron ============

class ModulatedAttentionBlockMegatron(nn.Module):
    """DiT block (time token 模式: 不再使用 AdaLN，纯 pre-norm transformer)"""

    def __init__(
        self,
        hidden_size,
        layer_idx,
        num_attention_heads=32,
        num_key_value_heads=8,
        attention_dropout=0.0,
        config=None,
        adaln_dim=256,
        qk_norm=False,
    ):
        super().__init__()
        self.hidden_size = hidden_size

        self.attn = DiTAttentionMegatron(
            hidden_size=hidden_size,
            layer_idx=layer_idx,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            attention_dropout=attention_dropout,
            config=config,
            qk_norm=qk_norm,
        )

        self.mlp = MLPMegatron(
            self.hidden_size,
            self.hidden_size * 4,
            config=config,
        )

        self.input_layernorm = RMSNormMegatron(self.hidden_size, eps=1e-6)
        self.post_attention_layernorm = RMSNormMegatron(self.hidden_size, eps=1e-6)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        past_key_value=None,
        output_attentions=False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        """Pre-norm transformer block: time 信息通过 prepended time token 经 attention 注入。"""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, self_attn_weights = self.attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        return outputs


# ============ DiTRotaryEmbeddingMegatron ============

class DiTRotaryEmbeddingMegatron(nn.Module):
    """支持 2D 位置的 Rotary Position Embedding"""
    
    def __init__(
        self,
        dim=None,
        max_position_embeddings=2048,
        base=10000,
        scaling_factor=1.0,
    ):
        super().__init__()
        self.dim = dim
        self.base = base
        self.max_position_embeddings = max_position_embeddings

        # 为 1D 和 2D 位置编码初始化不同的频率
        # 2D: h 和 w 各使用 dim // 4，总共 dim // 2
        # 1D: 使用 dim // 2
        inv_freq_2d = 1.0 / (base ** (torch.arange(0, dim // 4, 2).float() / (dim // 4)))
        self.register_buffer("inv_freq_2d", inv_freq_2d, persistent=False)

        # 1D 使用更长的频率
        inv_freq_1d = 1.0 / (base ** (torch.arange(0, dim // 2, 2).float() / (dim // 2)))
        self.register_buffer("inv_freq_1d", inv_freq_1d, persistent=False)

        # 为了兼容，默认使用 2D 的（旧的 inv_freq）
        self.register_buffer("inv_freq", inv_freq_2d, persistent=False)

        self.attention_scaling = 1.0

        # 用于缓存的参数
        self.max_seq_len_cached = max_position_embeddings
        self.max_h_cached = int(max_position_embeddings ** 0.5)
        self.max_w_cached = int(max_position_embeddings ** 0.5)
    
    @torch.no_grad()
    def forward(self, x, position_ids):
        """
        支持 1D 和 2D 位置编码，支持 packing

        Args:
            x: 输入张量 [N, ...] 或 [batch, seq_len, ...]
            position_ids:
                - 1D: [N] 或 [batch, seq_len]
                - 2D: tuple of (h_ids, w_ids), each [N] 或 [batch, seq_len]
        """
        # 检查是否为 2D 位置
        if isinstance(position_ids, tuple) and len(position_ids) == 2:
            h_ids, w_ids = position_ids
            return self._forward_2d(x, h_ids, w_ids)
        else:
            return self._forward_1d(x, position_ids)

    def _forward_1d(self, x, position_ids):
        """1D 位置编码，支持 packing"""
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)  # [1, N]
            squeeze_output = True
        else:
            squeeze_output = False

        # 使用 1D 专用的 inv_freq
        inv_freq_expanded = self.inv_freq_1d[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"

        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)  # 复制一倍匹配完整维度
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        if squeeze_output:
            cos, sin = cos.squeeze(0), sin.squeeze(0)

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    def _forward_2d(self, x, h_ids, w_ids):
        """
        2D 位置编码，支持 packing

        Args:
            x: 输入张量 [N, ...] 或 [batch, seq_len, ...]
            h_ids: 高度位置 ID [N] 或 [batch, seq_len]
            w_ids: 宽度位置 ID [N] 或 [batch, seq_len]

        Returns:
            cos, sin: 形状与 h_ids/w_ids 相同的 [N, dim] 或 [batch, seq_len, dim]
        """
        if h_ids.dim() == 1:
            h_ids = h_ids.unsqueeze(0)
            w_ids = w_ids.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False

        batch_size, seq_len = h_ids.shape

        # 使用 2D 专用的 inv_freq
        inv_freq = self.inv_freq_2d  # [dim // 4]
        inv_freq_expanded = inv_freq[None, :, None].float().expand(batch_size, -1, 1).to(x.device)

        h_ids_expanded = h_ids[:, None, :].float()
        w_ids_expanded = w_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"

        with torch.autocast(device_type=device_type, enabled=False):
            h_freqs = (inv_freq_expanded.float() @ h_ids_expanded.float()).transpose(1, 2)
            w_freqs = (inv_freq_expanded.float() @ w_ids_expanded.float()).transpose(1, 2)

            freqs = torch.cat([h_freqs, w_freqs], dim=-1)
            emb = torch.cat([freqs, freqs], dim=-1)

            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        if squeeze_output:
            cos, sin = cos.squeeze(0), sin.squeeze(0)

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ============ PostProjectionTransformerMegatron ============

class PostProjectionTransformerMegatron(nn.Module):
    """Transformer blocks over flattened RGB patch predictions.

    This module is intentionally separate from ``UMMGenProjectorMegatron``. It
    consumes the existing ``[N, C*P*P]`` projection, reuses the same packed
    per-image 2D coordinates, and preserves the input/output shape. Each block
    is an exact identity at initialization because its attention output and MLP
    down projections are zero-initialized by ``ModulatedAttentionBlockMegatron``.
    """

    def __init__(
        self,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        layers_num,
        config=None,
        recompute=False,
        qk_norm=False,
    ):
        super().__init__()
        if layers_num <= 0:
            raise ValueError(
                f"PostProjectionTransformerMegatron requires layers_num > 0, got {layers_num}"
            )
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "post-projection hidden size must be divisible by attention heads: "
                f"hidden_size={hidden_size}, heads={num_attention_heads}"
            )

        self.hidden_size = hidden_size
        self.recompute = recompute
        self.layers = nn.ModuleList([
            ModulatedAttentionBlockMegatron(
                hidden_size=hidden_size,
                layer_idx=layer_idx,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                config=config,
                qk_norm=qk_norm,
            )
            for layer_idx in range(layers_num)
        ])
        for layer in self.layers:
            # Attention already zero-initializes o_proj. Zero the MLP output as
            # well so every newly added block is an exact residual identity.
            nn.init.zeros_(layer.mlp.down_proj.weight)
        self.rotary_emb = DiTRotaryEmbeddingMegatron(
            dim=hidden_size // num_attention_heads,
            max_position_embeddings=2048,
            base=10000,
            scaling_factor=1.0,
        )
        mark_tp_replicated(self)

    @staticmethod
    def _layer_forward(layer, hidden_states, position_embeddings, cu_seqlens, max_seqlen):
        return layer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )

    def forward(self, x, position_ids, max_seqlen=None):
        """Apply per-image packed non-causal attention without a time token."""
        if x.dim() != 2 or x.shape[-1] != self.hidden_size:
            raise ValueError(
                "post-projection transformer expected [N, hidden_size] input with "
                f"hidden_size={self.hidden_size}, got shape={tuple(x.shape)}"
            )
        if not isinstance(position_ids, tuple) or len(position_ids) != 2:
            raise ValueError("position_ids must be a tuple of (h_ids, w_ids)")

        h_ids, w_ids = position_ids
        if h_ids.shape != w_ids.shape or h_ids.numel() != x.shape[0]:
            raise ValueError(
                "post-projection position IDs must align with input tokens: "
                f"h={tuple(h_ids.shape)}, w={tuple(w_ids.shape)}, N={x.shape[0]}"
            )
        if x.shape[0] == 0:
            return x

        is_new_image = torch.zeros(
            x.shape[0], dtype=torch.bool, device=x.device
        )
        is_new_image[0] = True
        is_new_image[1:] = (h_ids[1:] == 0) & (w_ids[1:] == 0)
        image_starts = torch.where(is_new_image)[0]
        cu_seqlens = torch.cat([
            image_starts,
            image_starts.new_tensor([x.shape[0]]),
        ]).to(torch.int32)
        segment_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        if max_seqlen is None:
            # Compatibility path only. Training passes a CPU-side hint to avoid
            # synchronizing the GPU on every micro-batch.
            max_seqlen = int(segment_lengths.max().item())

        position_embeddings = self.rotary_emb(x, position_ids)
        hidden_states = x
        for layer in self.layers:
            if self.recompute and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    self._layer_forward,
                    layer,
                    hidden_states,
                    position_embeddings,
                    cu_seqlens,
                    max_seqlen,
                    use_reentrant=True,
                )[0]
            else:
                hidden_states = layer(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                )[0]
        return hidden_states


# ============ UMMGenProjectorMegatron ============

class UMMGenProjectorMegatron(nn.Module):
    """
    支持 packing 和 2D 位置编码的 UMMGenProjector (time token 模式; 不做张量并行)

    输入格式（packing 模式）：
        x: [N, embed_dim] (打包后的 image tokens)
        time_embeds: [N, adaln_dim] (token 级别时间嵌入，同图共享)
        position_ids: tuple([N], [N]) - 2D 位置编码 (h_ids, w_ids)

    内部流程：
        1. 取每张图首 token 的 time_emb，过 time_proj → [K, embed_dim]
        2. 在每段图首 prepend 该 time token，构造长度 N+K 的新序列
        3. time token 不过 RoPE (cos=1, sin=0)，image token 正常 RoPE
        4. 走 transformer 层后剥掉 time token，进 final layer
    """

    def __init__(
        self,
        embed_dim,
        num_attention_heads,
        num_key_value_heads,
        patch_size,
        output_dim,
        layers_num,
        config=None,
        final_conv_type="none",  # kept for backward compat, ignored
        recompute=False,
        adaln_dim=256,
        zero_init_final_layer=True,
        qk_norm=False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.recompute = recompute

        # Time token projection: 把 [adaln_dim] 时间嵌入投到 [embed_dim]，
        # 作为 prepended time token 参与 attention，替代原 AdaLN 注入路径。
        # Bias is zero-initialized by DenseLinear.
        self.time_proj = DenseLinear(
            adaln_dim,
            embed_dim,
            bias=True,
            init_method=nn.init.xavier_uniform_,
            config=config,
        )

        # Transformer 层
        self.diffusion_head_a = nn.ModuleList([
            ModulatedAttentionBlockMegatron(
                hidden_size=embed_dim,
                layer_idx=layer_idx,
                num_attention_heads=num_attention_heads,
                num_key_value_heads=num_key_value_heads,
                config=config,
                adaln_dim=adaln_dim,
                qk_norm=qk_norm,
            ) for layer_idx in range(layers_num)
        ])

        # 最终输出层
        self.diffusion_head_b = FinalLayerMegatron(
            hidden_size=embed_dim,
            patch_size=patch_size,
            out_channels=output_dim,
            config=config,
            adaln_dim=adaln_dim,
            zero_init=zero_init_final_layer,
        )

        # Rotary Embedding
        self.rotary_emb = DiTRotaryEmbeddingMegatron(
            dim=embed_dim // num_attention_heads,
            max_position_embeddings=2048,
            base=10000,
            scaling_factor=1.0,
        )
        mark_tp_replicated(self)

    @staticmethod
    def _layer_forward(layer, hidden_states, position_embeddings, cu_seqlens, max_seqlen):
        return layer(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )

    def forward(
        self,
        x,
        time_embeds,
        position_ids,
        max_seqlen=None,
    ):
        """
        前向传播，packing 模式 (time token 模式)

        Args:
            x: 输入张量 [N, embed_dim]
            time_embeds: 时间嵌入 [N, adaln_dim] (token 级别，同图共享同一 time emb)
            position_ids: tuple of (h_ids, w_ids), each [N] - 2D 位置编码

        Returns:
            v_pred: 预测的速度/噪声 [N, output_dim]
        """
        assert isinstance(position_ids, tuple) and len(position_ids) == 2, \
            "position_ids must be a tuple of (h_ids, w_ids) for packing mode"

        # 原图像 token 的 RoPE 位置编码
        cos_img, sin_img = self.rotary_emb(x, position_ids)  # [N, head_dim] each

        h_ids, w_ids = position_ids
        N = x.shape[0]
        device = x.device

        # 找每张图的起点 (h=0,w=0)
        is_new_image = torch.zeros(N, dtype=torch.bool, device=device)
        is_new_image[0] = True
        is_new_image[1:] = (h_ids[1:] == 0) & (w_ids[1:] == 0)
        image_starts = torch.where(is_new_image)[0]  # [K]
        K = image_starts.shape[0]

        # 原 cu_seqlens (image-only)
        cu_seqlens_orig = torch.cat([
            image_starts,
            torch.tensor([N], device=device, dtype=image_starts.dtype)
        ])
        seg_lens = cu_seqlens_orig[1:] - cu_seqlens_orig[:-1]  # [K]

        # === 抽取 per-image time emb 并投影到 embed_dim ===
        # 同图所有 token 的 time emb 相同，取每段首 token 即可
        per_img_time = time_embeds[image_starts]  # [K, adaln_dim]
        time_token, _ = self.time_proj(per_img_time)  # [K, embed_dim]
        time_token = time_token.to(x.dtype)

        # === 在每段图像首位 prepend time token，构造新序列 ===
        N_new = N + K
        # time token 在新序列中的位置: image_starts + arange(K)
        time_token_positions = image_starts + torch.arange(K, device=device)
        is_time_token = torch.zeros(N_new, dtype=torch.bool, device=device)
        is_time_token[time_token_positions] = True

        new_x = x.new_zeros((N_new, x.shape[-1]))
        new_x[is_time_token] = time_token
        new_x[~is_time_token] = x

        # === 新序列的 RoPE: time token 不参与 RoPE (cos=1, sin=0) ===
        rope_dim = cos_img.shape[-1]
        cos_new = cos_img.new_ones((N_new, rope_dim))
        sin_new = sin_img.new_zeros((N_new, rope_dim))
        cos_new[~is_time_token] = cos_img
        sin_new[~is_time_token] = sin_img
        position_embeddings = (cos_new, sin_new)

        # === 新 cu_seqlens: 每段 +1 token ===
        new_seg_lens = seg_lens + 1  # [K]
        cu_seqlens = torch.cat([
            torch.zeros(1, device=device, dtype=new_seg_lens.dtype),
            new_seg_lens.cumsum(0)
        ]).to(torch.int32)
        if max_seqlen is None:
            # Compatibility path for callers that do not provide the CPU-side
            # per-image length hint (for example, the legacy sampler).
            max_seqlen = new_seg_lens.max().item()

        # === 通过 Transformer 层 ===
        hidden_states = new_x
        for layer in self.diffusion_head_a:
            if self.recompute and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    self._layer_forward,
                    layer,
                    hidden_states,
                    position_embeddings,
                    cu_seqlens,
                    max_seqlen,
                    use_reentrant=True,
                )[0]
            else:
                hidden_states = layer(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                )[0]

        # === 剥掉 time token，只保留 image token 进 final layer ===
        hidden_states = hidden_states[~is_time_token]  # [N, embed_dim]

        v_pred = self.diffusion_head_b(hidden_states)
        return v_pred
