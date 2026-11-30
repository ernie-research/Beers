from dataclasses import dataclass
from typing import Any, Dict, Optional
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.bridge.models.qwen_vl.qwen3_vl_provider import Qwen3VLModelProvider
from model.transfusion.transfusion_qwen3vl_model import TransfusionQwen3VLModel


def _transfusion_provide(self, pre_process=None, post_process=None, vp_stage=None):
    """provide 公共逻辑: 构造 TransfusionQwen3VLModel 并冻结。"""
    language_transformer_config = self
    hf_vision_config = self.vision_config

    language_transformer_layer_spec = get_gpt_layer_with_transformer_engine_spec(
        qk_layernorm=self.qk_layernorm,
        normalization="RMSNorm",
        fp8=False,
    )

    model = TransfusionQwen3VLModel(
        language_transformer_config=language_transformer_config,
        language_transformer_layer_spec=language_transformer_layer_spec,
        vision_transformer_config=hf_vision_config,
        pre_process=pre_process,
        post_process=post_process,
    )

    if (
        self.train_only_hi_gate_and_diffusion_head_high
        and self.freeze_diffusion_head_high_last_3_layers_and_b
    ):
        raise ValueError(
            "train_only_hi_gate_and_diffusion_head_high cannot be combined with "
            "freeze_diffusion_head_high_last_3_layers_and_b"
        )

    if self.train_only_hi_gate_and_diffusion_head_high and self.freeze_hi_gate:
        raise ValueError(
            "train_only_hi_gate_and_diffusion_head_high cannot be combined with "
            "freeze_hi_gate: the former trains cheers_hi_gate, the latter freezes it"
        )

    if self.train_only_hi_gate_and_diffusion_head_high:
        model.train_only_hi_gate_and_diffusion_head_high()
    else:
        if self.freeze_language_model or self.freeze_vision_model or self.freeze_vision_projection:
            model.freeze(
                freeze_language_model=self.freeze_language_model,
                freeze_vision_model=self.freeze_vision_model,
                freeze_vision_projection=self.freeze_vision_projection,
            )

        if self.freeze_diffusion_head_high_last_3_layers_and_b:
            model.freeze_diffusion_head_high_last_3_layers_and_b()

        if self.freeze_hi_gate:
            model.freeze_hi_gate()

        if self.freeze_cheers_time_embeddings:
            model.freeze_cheers_time_embeddings()

    for p in model.parameters():
        if not hasattr(p, 'main_grad'):
            p.main_grad = None

    return model


@dataclass
class TransfusionQwen3VLProvider(Qwen3VLModelProvider):
    """Transfusion provider for dense Qwen3-VL (e.g. 4B) — cheers 模式。"""

    vit_recompute: bool = False

    # Cheers mode: ViT 统一编码器 + pixel 空间扩散
    AdLN_dim: int = 256
    diffusion_head_recompute: bool = False
    # 两级 DiT head 层数 (yaml 可配)
    diffusion_head_low_layers: int = 4
    diffusion_head_high_layers: int = 6
    diffusion_head_high_post_layers: int = 0
    # Per-head RMSNorm on q/k in every DiT attention layer (low/high/high_post).
    diffusion_head_qk_norm: bool = True
    # Per-image dropout probability for HiGate's high-resolution ViT residual.
    hi_gate_drop_prob: float = 0.0
    # Which ViT layer supplies HiGate's high_info: 0 = patch_embed output
    # (before pos_embed), N = output of the Nth ViT block.
    hi_gate_high_info_layer: int = 0
    freeze_diffusion_head_high_last_3_layers_and_b: bool = False
    train_only_hi_gate_and_diffusion_head_high: bool = False
    # Freeze cheers_hi_gate only (gate MLP + its LayerNorms); everything else
    # follows the remaining freeze flags.
    freeze_hi_gate: bool = False
    # Freeze cheers_time_embeddings (low/high timestep MLPs). Note it is
    # zero-init, so freezing it without a trained checkpoint keeps it at 0.
    freeze_cheers_time_embeddings: bool = False
    # Saved in run_config.yaml to record the prediction target (x0 vs velocity).
    predict_x0: bool | None = None
    # Persist non-ConfigContainer Transfusion semantics in run_config.yaml so
    # exact resume can reject silent scheduler/data-conditioning drift.
    transfusion_training_signature: Optional[Dict[str, Any]] = None

    def provide(self, pre_process=None, post_process=None, vp_stage=None):
        return _transfusion_provide(self, pre_process, post_process, vp_stage)
