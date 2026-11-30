"""HiGate with a bottleneck adapter on normalized patch embeddings."""

import math

import torch
import torch.nn as nn
from megatron.core import tensor_parallel
from megatron.core.transformer import MegatronModule
import megatron.core.parallel_state as mpu


class HiGate(MegatronModule):
    """Fuse low semantic features with normalized patch embedding features.

    hi_info = Adapter(LN(patch_embedding))
    output = LN(low_info + gate(low_info) * LN(hi_info))

    gate_fc2 starts at zero. The caller supplies the original patch embedding
    as high_info, with the same interface as before.
    """

    def __init__(self, config, embed_dim):
        super().__init__(config=config)
        try:
            tp_size = mpu.get_tensor_model_parallel_world_size()
        except Exception:
            tp_size = getattr(config, "tensor_model_parallel_size", 1)
        self.use_megatron_parallel = tp_size > 1
        bottleneck_dim = 64
        if self.use_megatron_parallel and bottleneck_dim % tp_size:
            raise ValueError("HiGate bottleneck dimension 64 must be divisible by TP size")

        if self.use_megatron_parallel:
            self.gate_fc1 = tensor_parallel.ColumnParallelLinear(
                embed_dim, embed_dim, config=config,
                init_method=lambda weight: nn.init.normal_(weight, std=0.02),
                bias=True, gather_output=False,
            )
            self.gate_fc2 = tensor_parallel.RowParallelLinear(
                embed_dim, 1, config=config, init_method=nn.init.zeros_,
                bias=True, input_is_parallel=True, skip_bias_add=False,
            )
            self.hi_adapter_fc1 = tensor_parallel.ColumnParallelLinear(
                embed_dim, bottleneck_dim, config=config,
                init_method=lambda weight: nn.init.normal_(weight, std=0.02),
                bias=True, gather_output=False,
            )
            self.hi_adapter_fc2 = tensor_parallel.RowParallelLinear(
                bottleneck_dim, embed_dim, config=config,
                init_method=lambda weight: nn.init.normal_(weight, std=0.02),
                bias=True, input_is_parallel=True, skip_bias_add=False,
            )
        else:
            self.gate_fc1 = nn.Linear(embed_dim, embed_dim, bias=True)
            self.gate_fc2 = nn.Linear(embed_dim, 1, bias=True)
            nn.init.normal_(self.gate_fc1.weight, std=0.02)
            nn.init.zeros_(self.gate_fc2.weight)
            self.hi_adapter_fc1 = nn.Linear(embed_dim, bottleneck_dim, bias=True)
            self.hi_adapter_fc2 = nn.Linear(bottleneck_dim, embed_dim, bias=True)
            nn.init.normal_(self.hi_adapter_fc1.weight, std=0.02)
            nn.init.normal_(self.hi_adapter_fc2.weight, std=0.02)

        self.activation = nn.SiLU()
        self.patch_info_norm = nn.LayerNorm(embed_dim)
        self.hi_info_norm = nn.LayerNorm(embed_dim)
        self.layer_norm = nn.LayerNorm(embed_dim)
        nn.init.zeros_(self.gate_fc1.bias)
        nn.init.zeros_(self.gate_fc2.bias)
        nn.init.zeros_(self.hi_adapter_fc1.bias)
        nn.init.zeros_(self.hi_adapter_fc2.bias)

    def _compute_gate(self, low_info):
        if self.use_megatron_parallel:
            gate_hidden, _ = self.gate_fc1(low_info)
            hi_gate, _ = self.gate_fc2(self.activation(gate_hidden))
        else:
            hi_gate = self.gate_fc2(self.activation(self.gate_fc1(low_info)))
        return hi_gate
        # For the separate bounded-gate experiment, use:
        # return torch.tanh(hi_gate)

    def _fuse(self, low_info, hi_info, hi_gate, keep_mask):
        hi_term = hi_gate * self.hi_info_norm(hi_info)
        if keep_mask is not None:
            hi_term = hi_term * keep_mask.to(hi_term.dtype)
        return self.layer_norm(low_info + hi_term)

    @staticmethod
    def _gate_heat_map(hi_gate):
        hi_gate_map = hi_gate[0, :, 0]
        seq_len = hi_gate_map.shape[0]
        side = math.isqrt(seq_len)
        if side * side != seq_len:
            raise ValueError(f"Gate heat map requires square token count, got {seq_len}")
        return hi_gate_map.view(side, side).detach().float().cpu().numpy()

    def forward(
        self,
        low_info,
        high_info,
        keep_mask=None,
        heat_map=False,
        monitor=None,
        monitor_metadata=None,
    ):
        if low_info.shape != high_info.shape:
            raise ValueError(
                f"HiGate low/patch shapes differ: {low_info.shape} vs {high_info.shape}"
            )
        hi_gate = self._compute_gate(low_info)
        patch_norm = self.patch_info_norm(high_info)
        if self.use_megatron_parallel:
            hi_hidden, _ = self.hi_adapter_fc1(patch_norm)
            hi_info, _ = self.hi_adapter_fc2(self.activation(hi_hidden))
        else:
            hi_info = self.hi_adapter_fc2(
                self.activation(self.hi_adapter_fc1(patch_norm))
            )
        output = self._fuse(low_info, hi_info, hi_gate, keep_mask)
        if monitor is not None:
            metadata = monitor_metadata or {}
            monitor.record(
                low_info,
                hi_gate * self.hi_info_norm(hi_info),
                token_splits=metadata.get("token_splits"),
                timesteps=metadata.get("timesteps"),
                sigmas=metadata.get("sigmas"),
                keep_mask=keep_mask,
            )
        if heat_map:
            return output, self._gate_heat_map(hi_gate)
        return output
