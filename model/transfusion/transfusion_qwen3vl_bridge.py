"""
Transfusion Qwen3-VL Bridge: Megatron <-> HuggingFace checkpoint conversion.

Extends the standard (dense) Qwen3VLBridge with
mappings for the shared transfusion timestep embedders (time_embeddings,
time_token) and the ViT channel-normalization buffers. The cheers diffusion
heads (cheers_time_embeddings, diffusion_head_low, cheers_hi_gate,
diffusion_head_high) are exported directly by export_transfusion_ckpt.py via
manual state extraction, so they are not mapped here.

Usage:
    # Register this bridge before using AutoBridge
    import model.transfusion.transfusion_qwen3vl_bridge  # noqa: F401

    from megatron.bridge import AutoBridge
    bridge = AutoBridge.from_hf_pretrained(hf_model_path, trust_remote_code=True)
    bridge.export_ckpt(megatron_path, hf_path)
"""

import dataclasses

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import ReplicatedMapping
from megatron.bridge.models.qwen_vl.qwen3_vl_bridge import Qwen3VLBridge

from model.transfusion.transfusion_qwen3vl_model import TransfusionQwen3VLModel
from model.transfusion.transfusion_qwen3vl_provider import TransfusionQwen3VLProvider


def _build_transfusion_mappings() -> list:
    """Build the list of ReplicatedMappings for shared transfusion parameters.

    The transfusion timestep embedders live outside the LLM. Only the shared
    timestep embedders (time_embeddings, time_token) and
    the ViT channel-normalization buffers are mapped here; the cheers diffusion
    heads are handled by manual extraction in export_transfusion_ckpt.py.
    """
    mappings = [
        # ---- time_embeddings (TimestepEmbedder: nn.Sequential MLP) ----
        # mlp.0 = nn.Linear (frequency_embedding_size -> hidden_size)
        ReplicatedMapping(
            megatron_param="time_embeddings.mlp.0.weight",
            hf_param="transfusion.time_embeddings.mlp.0.weight",
        ),
        ReplicatedMapping(
            megatron_param="time_embeddings.mlp.0.bias",
            hf_param="transfusion.time_embeddings.mlp.0.bias",
        ),
        # mlp.2 = nn.Linear (hidden_size -> hidden_size)
        ReplicatedMapping(
            megatron_param="time_embeddings.mlp.2.weight",
            hf_param="transfusion.time_embeddings.mlp.2.weight",
        ),
        ReplicatedMapping(
            megatron_param="time_embeddings.mlp.2.bias",
            hf_param="transfusion.time_embeddings.mlp.2.bias",
        ),

        # ---- time_token (TimestepEmbedder: nn.Sequential MLP) ----
        ReplicatedMapping(
            megatron_param="time_token.mlp.0.weight",
            hf_param="transfusion.time_token.mlp.0.weight",
        ),
        ReplicatedMapping(
            megatron_param="time_token.mlp.0.bias",
            hf_param="transfusion.time_token.mlp.0.bias",
        ),
        ReplicatedMapping(
            megatron_param="time_token.mlp.2.weight",
            hf_param="transfusion.time_token.mlp.2.weight",
        ),
        ReplicatedMapping(
            megatron_param="time_token.mlp.2.bias",
            hf_param="transfusion.time_token.mlp.2.bias",
        ),

        # ---- ViT channel normalization buffers ----
        ReplicatedMapping(
            megatron_param="vit_channel_mean",
            hf_param="transfusion.vit_channel_mean",
        ),
        ReplicatedMapping(
            megatron_param="vit_channel_std",
            hf_param="transfusion.vit_channel_std",
        ),
        ReplicatedMapping(
            megatron_param="vit_stats_count",
            hf_param="transfusion.vit_stats_count",
        ),
    ]

    # These HF keys don't exist in the original Qwen3-VL model —
    # they are new parameters added by transfusion training.
    # Set allow_hf_name_mismatch so the bridge doesn't skip them.
    for m in mappings:
        m.allow_hf_name_mismatch = True

    return mappings


@MegatronModelBridge.register_bridge(
    source="TransfusionQwen3VLForConditionalGeneration",
    target=TransfusionQwen3VLModel,
)
class TransfusionQwen3VLBridge(Qwen3VLBridge):
    """
    Bridge for converting between HuggingFace and Megatron formats
    for the Transfusion Qwen3-VL (Dense) model.

    Inherits all standard Qwen3-VL language + vision mappings from Qwen3VLBridge,
    and adds mappings for transfusion-specific parameters.
    """

    def provider_bridge(self, hf_pretrained) -> TransfusionQwen3VLProvider:
        """Create a TransfusionQwen3VLProvider from a HuggingFace pretrained config."""
        base_provider = super().provider_bridge(hf_pretrained)
        kwargs = {f.name: getattr(base_provider, f.name) for f in dataclasses.fields(base_provider)}
        return TransfusionQwen3VLProvider(**kwargs)

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Merge base Qwen3-VL mappings with transfusion-specific mappings."""
        base_registry = super().mapping_registry()
        all_mappings = list(base_registry.mappings) + _build_transfusion_mappings()
        return MegatronMappingRegistry(*all_mappings)
