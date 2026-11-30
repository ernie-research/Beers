"""
Transfusion 采样工具 — 在 Megatron 训练环境中直接调用 TransfusionQwen3VLModel 进行推理采样。

功能:
  - predict_eps: 单步 x0 预测
  - sample_images: 完整去噪循环

用法:
  在 training loop 中定期调用 sample_and_save() 即可。
"""

import math
import logging
from typing import List

import torch

from model.transfusion.schedulers import FlowMatchScheduler

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
#  Token IDs (与 transfusion_task_encoder.py 一致)
# ═══════════════════════════════════════════════════════════════
IMG_PAD_ID = 151655     # <image>
BOI_ID = 151652         # <image_start>  (repurposed as BOI)
EOI_ID = 151653         # <image_end>    (repurposed as EOI)
TIME_TOKEN_ID = 151661  # <time_token>

IM_START_ID = 151644    # <|im_start|>
IM_END_ID = 151645      # <|im_end|>
EOS_ID = 151645         # <|im_end|>
NL_ID = 198             # \n
USER_ID = 872           # "user"
ASSISTANT_ID = 77091    # "assistant"
def _pixel_values_to_image(pixel_values, grid_thw, image_idx=0,
                           patch_size=16, temporal_patch_size=2,
                           merge_size=2, in_channels=3,
                           image_mean=0.5, image_std=0.5):
    """
    从 Qwen2VLImageProcessor 输出的 pixel_values 反推回 [0,1] 范围的 [1,C,H,W] 图片。

    pixel_values: [N_total, patch_dim] — processor 输出的 patchified tensor
    grid_thw: [num_images, 3] — (T, H_patches, W_patches)
    image_idx: 提取第几张图片
    """
    P = patch_size
    TP = temporal_patch_size
    C = in_channels
    MS = merge_size

    T = int(grid_thw[image_idx, 0])
    H = int(grid_thw[image_idx, 1])
    W = int(grid_thw[image_idx, 2])
    n_tokens = T * H * W

    # 算 offset
    start = 0
    for j in range(image_idx):
        start += int(grid_thw[j, 0] * grid_thw[j, 1] * grid_thw[j, 2])
    pv = pixel_values[start:start + n_tokens]  # [N, patch_dim]

    H_blocks = H // MS
    W_blocks = W // MS

    # 反转 processor 的 transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    # 从 (T, H_blocks, W_blocks, MS, MS, C, TP, P, P) 恢复到
    # (T, TP, C, H_blocks, MS, P, W_blocks, MS, P)
    inv_perm = [0, 6, 5, 1, 3, 7, 2, 4, 8]
    patches = pv.reshape(T, H_blocks, W_blocks, MS, MS, C, TP, P, P)
    patches = patches.permute(*inv_perm)
    patches = patches.reshape(T * TP, C, H * P, W * P)

    # 取第一帧，反归一化
    frame = patches[0].float()  # [C, H*P, W*P]
    frame = frame * image_std + image_mean
    return frame.unsqueeze(0).clamp(0, 1)  # [1, C, H*P, W*P]



# ═══════════════════════════════════════════════════════════════
#  构造推理输入
# ═══════════════════════════════════════════════════════════════

def build_sampling_sequence(tokenizer, prompt, H: int, W: int):
    """
    构造 T2I 采样的 token 序列 — 与训练时的 chat template 对齐。

    训练格式:
        <|im_start|>user\n{instruction}{prompt}<|im_end|>\n
        <|im_start|>assistant\n<BOI><TIME><IMG_PAD × H*W><EOI><|im_end|>

    Args:
        tokenizer: HF tokenizer 或 Megatron tokenizer
        prompt: 文本字符串（会被编码），或者 token id 列表（直接使用，避免 BPE 差异）
        H, W: patch grid size (merge-block 粒度)

    Returns:
        input_ids: (1, L) long tensor
    """
    # 如果 prompt 是 token id 列表，直接使用
    if isinstance(prompt, (list, tuple)):
        text_ids = list(prompt)
    else:
        # 兼容 Megatron DefaultTokenizerText (tokenize) 和 HF tokenizer (encode)
        if hasattr(tokenizer, 'encode'):
            text_ids = tokenizer.encode(prompt, add_special_tokens=False)
        else:
            text_ids = tokenizer.tokenize(prompt)

    if hasattr(tokenizer, 'encode'):
        nl_ids = tokenizer.encode("\n", add_special_tokens=False)
        user_ids = tokenizer.encode("user", add_special_tokens=False)
        assistant_ids = tokenizer.encode("assistant", add_special_tokens=False)
    else:
        # NullTokenizer 不支持原始文本 tokenize，使用硬编码的 Qwen3 token ID
        nl_ids = [NL_ID]
        user_ids = [USER_ID]
        assistant_ids = [ASSISTANT_ID]

    num_image_tokens = H * W

    # 对齐训练时的 Qwen3-VL chat template
    seq = (
        [IM_START_ID] + user_ids + nl_ids       # <|im_start|>user\n
        + text_ids                                # {prompt}
        + [IM_END_ID] + nl_ids                   # <|im_end|>\n
        + [IM_START_ID] + assistant_ids + nl_ids  # <|im_start|>assistant\n
        + [BOI_ID]                                # <|vision_start|>
        + [TIME_TOKEN_ID]                         # <time_token>
        + [IMG_PAD_ID] * num_image_tokens         # <|image_pad|> × H*W
        + [EOI_ID]                                # <|vision_end|>
        + [EOS_ID]                                # <|im_end|>
    )

    # seq = (
    #     text_ids                                # {prompt}
    #     + [BOI_ID]                                # <|vision_start|>
    #     + [TIME_TOKEN_ID]                         # <time_token>
    #     + [IMG_PAD_ID] * num_image_tokens         # <|image_pad|> × H*W
    #     + [EOI_ID]                                # <|vision_end|>
    # )

    input_ids = torch.tensor([seq], dtype=torch.long)

    return input_ids


def build_sampling_startend(input_ids: torch.Tensor, device="cpu"):
    """
    构造与训练一致的 startend_row_indices: [1, 1, L, 2]

    与 transfusion_task_encoder.py 中的 create_sample_startend_row_indices
    (bidirectional=True) 保持完全一致。

    关键区别 (与旧版相比):
      1. LTS 初始化为 max(L-1, 0) 而非 L (与训练一致)
      2. TIME token (BOI+1) 不参与图像双向注意力，只有 IMG_PAD tokens 双向
         patch 范围: s+2 .. e-1 (跳过 BOI 和 TIME)
      3. UTE 起始设为 s+2 (第一个 IMG_PAD 位置)

    Args:
        input_ids: [1, L] 或 [L] 的 token ids
        device: 目标设备

    Returns:
        indices: [1, 1, L, 2] FlashMask 格式的 startend_row_indices
    """
    if input_ids.dim() == 2:
        input_ids = input_ids[0]  # [L]

    input_ids = input_ids.to(device)
    L = len(input_ids)

    # === 1. 初始化: 标准 Causal Attention ===
    col_idx = torch.arange(L, device=device, dtype=torch.int32)
    # NOTE: 与训练一致, LTS = max(L-1, 0)
    LTS = torch.full((L,), max(L - 1, 0), device=device, dtype=torch.int32)
    UTE = col_idx.clone()

    # === 2. 找到图像区域并修改 ===
    starts = (input_ids == BOI_ID).nonzero(as_tuple=True)[0]
    ends = (input_ids == EOI_ID).nonzero(as_tuple=True)[0]

    min_len = min(len(starts), len(ends))

    for k in range(min_len):
        s, e = starts[k], ends[k]
        # s: <boi> index, e: <eoi> index
        # s+1: <time> token — 不参与图像双向注意力
        # s+2 .. e-1: IMG_PAD tokens — 参与双向注意力

        # 图像内部双向注意力: 修改 UTE
        # 与训练一致: 只对 IMG_PAD columns (s+2 .. e-1) 设置双向
        # TIME token (s+1) 保持 causal
        patch_cols_mask = (col_idx > s + 1) & (col_idx < e)
        if patch_cols_mask.any():
            patch_start_idx = (s + 2).int()
            UTE[patch_cols_mask] = patch_start_idx

    # === 3. 格式封装: [1, 1, L, 2] ===
    indices = torch.stack([LTS, UTE], dim=-1).unsqueeze(0).unsqueeze(0)

    return indices


def build_sampling_position_ids(input_ids: torch.Tensor, H: int, W: int, device="cpu"):
    """
    构造 3-channel M-RoPE position_ids (3, 1, L) — 与训练的 _build_position_ids 完全一致。

    通过检测 IMG_PAD 连续块来定位图像区域，而不是依赖传入的索引参数。

    Args:
        input_ids: [1, L] 或 [L] 的 token ids
        H, W: 图像 patch grid 尺寸
        device: 目标设备

    Returns:
        position_ids: (3, 1, L) long tensor
    """
    if input_ids.dim() == 2:
        input_ids = input_ids[0]  # [L]

    input_ids = input_ids.to(device)
    L = len(input_ids)
    position_ids = torch.zeros(3, 1, L, dtype=torch.long, device=device)

    # 找出所有 IMG_PAD 连续块的 [start, end) 区间
    img_blocks = []
    in_block = False
    for i, tok in enumerate(input_ids.tolist()):
        if tok == IMG_PAD_ID:
            if not in_block:
                block_start = i
                in_block = True
        else:
            if in_block:
                img_blocks.append((block_start, i))
                in_block = False
    if in_block:
        img_blocks.append((block_start, L))

    # 无图像: 全部线性位置
    if not img_blocks:
        pos = torch.arange(L, device=device)
        position_ids[0, 0] = pos
        position_ids[1, 0] = pos
        position_ids[2, 0] = pos
        return position_ids

    pos = 0  # 当前 text position counter
    prev_end = 0
    T = 1  # 采样时 temporal 维度固定为 1

    for blk_start, blk_end in img_blocks:
        # 1. 图像块之前的 text tokens (包括 BOI, TIME 等)
        for i in range(prev_end, blk_start):
            position_ids[:, 0, i] = pos
            pos += 1

        # 2. 图像 tokens: 2D 空间位置
        K = blk_end - blk_start
        # 对于采样，假设单个图像块使用传入的 H, W
        # 如果有多个图像块，后续可以扩展为接受 image_thw_grids 参数
        assert K == H * W, f"Image block size {K} != H*W = {H}*{W} = {H*W}"

        offset = pos
        t_index = torch.zeros(K, dtype=torch.long, device=device)
        h_index = torch.arange(H, device=device).view(-1, 1).expand(-1, W).flatten()
        w_index = torch.arange(W, device=device).view(1, -1).expand(H, -1).flatten()

        position_ids[0, 0, blk_start:blk_end] = offset + t_index
        position_ids[1, 0, blk_start:blk_end] = offset + h_index
        position_ids[2, 0, blk_start:blk_end] = offset + w_index

        pos = offset + max(T, H, W)
        prev_end = blk_end

    # 3. 最后一个图像块之后的 text tokens (EOI + EOS 等)
    for i in range(prev_end, L):
        position_ids[:, 0, i] = pos
        pos += 1

    return position_ids


# ═══════════════════════════════════════════════════════════════
#  单步预测
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def predict_eps(
    model,
    input_ids,              # [B, L]
    latents,                # [num_img_tokens, latent_ch]
    timesteps,              # [1] scalar tensor
    startend_row_indices,   # [B, 1, L, 2]
    position_ids=None,      # [3, B, L]
    image_grid_thw=None,    # [num_images, 3] — cheers 模式必须传入
):
    """单步 x0 预测 (cheers 模式)。

    流程:
      1. Text embedding
      2. Latent → ViT patchify (cheers 像素 patch → vision_model)
      3. Timestep embedding 注入
      4. LM backbone forward (decoder)
      5. 两级 DiT head 提取 (cheers: low → unmerge → hi_gate → high)

    Args:
        model: TransfusionQwen3VLModel (unwrapped, no DDP)
        input_ids: [B, L] 完整序列 (含 BOI/TIME/IMG_PAD/EOI/EOS)
        latents: [num_img_tokens, latent_ch] 当前噪声状态
        timesteps: [B] 或 [1] 时间步 (0~1000 范围)
        startend_row_indices: [B, 1, L, 2] FlashMask 注意力掩码
        position_ids: [3, B, L] M-RoPE position IDs
        image_grid_thw: [num_images, 3] — cheers 模式必须传入 (T, H, W)

    Returns:
        eps: [num_img_tokens, latent_ch] 预测的 x0
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    input_ids = input_ids.to(device)
    latents = latents.to(device)
    timesteps = timesteps.to(device)
    startend_row_indices = startend_row_indices.to(device)
    if position_ids is not None:
        position_ids = position_ids.to(device)

    B, L = input_ids.shape

    # ── 1. Text embedding ──
    combined_embeddings = model.language_model.embedding(
        input_ids=input_ids,
        position_ids=None,
    ).clone()  # [L, B, H]

    # ── 2. Latent → ViT patchify + time_embedding (cheers) ──
    patch_embed_features = None
    # Cheers: latents [H*W, 768] (pixel patches, raster order) → patchify → ViT → merged
    assert image_grid_thw is not None, "cheers 模式必须传入 image_grid_thw"
    num_raw_patches = latents.shape[0]
    img_mask = (input_ids == IMG_PAD_ID)

    H_grid = int(image_grid_thw[0, 1])
    W_grid = int(image_grid_thw[0, 2])

    # DoubleTimestepEmbedder: timesteps_expanded → (low, high)
    timesteps_expanded = timesteps.expand(num_raw_patches)
    t_emb = model.cheers_time_embeddings(timesteps_expanded)
    model._gen_time_emb = t_emb

    # 还原为像素图 → 按 HF processor 的 patchification 转为 ViT 输入格式
    _ps, _ms, _tp, _ch = 16, 2, 2, 3
    img = latents.to(dtype).reshape(H_grid, W_grid, _ch, _ps, _ps)
    img = img.permute(2, 0, 3, 1, 4).reshape(_ch, H_grid * _ps, W_grid * _ps)
    vision_data = img.reshape(
        1, _ch, H_grid // _ms, _ms, _ps, W_grid // _ms, _ms, _ps,
    )
    vision_data = vision_data.permute(0, 2, 5, 3, 6, 1, 4, 7)
    vision_data = vision_data.unsqueeze(6).expand(
        -1, -1, -1, -1, -1, -1, _tp, -1, -1
    )
    vision_data = vision_data.reshape(
        H_grid * W_grid, _ch * _tp * _ps * _ps
    )

    _, merged_vision_embeds, _, patch_embed_features = model.vision_model(
        hidden_states=vision_data,
        grid_thw=image_grid_thw,
            patch_embed_output=True,
            high_info_layer=getattr(model, "hi_gate_high_info_layer", 0),
    )
    latents_proj = merged_vision_embeds

    # ── 3. 替换 IMG_PAD 位置的 embedding ──
    # combined_embeddings 是 [L, B, H], 转为 [B, L, H] 方便索引
    combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()
    combined_embeddings[img_mask] = latents_proj.to(combined_embeddings.dtype)

    # ── 4. 替换 TIME token 的 embedding ──
    time_mask = (input_ids == TIME_TOKEN_ID)  # [B, L]
    if time_mask.any():
        time_token_emb = model.time_token(timesteps)  # [B, lm_hidden]
        combined_embeddings[time_mask] = time_token_emb.to(combined_embeddings.dtype)

    # 转回 [L, B, H]
    combined_embeddings = combined_embeddings.transpose(0, 1).contiguous()

    # ── 5. LM backbone forward ──
    extra_block_kwargs = {
        "startend_row_indices": startend_row_indices,
        "causal": False,
    }

    lm_output = model.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=None,
        decoder_input=combined_embeddings,
        labels=None,
        inference_params=None,
        packed_seq_params=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        extra_block_kwargs=extra_block_kwargs,
    )
    # VL 模型通过 hook 捕获 hidden_states
    hidden_states = model._captured_hidden_states
    if hidden_states is None:
        raise AssertionError(
            f"Hidden states hook did not fire.\n"
            f"  model type: {type(model).__name__}\n"
            f"  Hint: hook is only registered when post_process=True"
        )
    config = model.language_model.config

    # SP 模式下 hidden_states 可能是 scattered 的，需要 all-gather
    if config.sequence_parallel:
        from megatron.core import tensor_parallel
        hidden_states = tensor_parallel.gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=False
        )

    # 确保 hidden_states 为 [B, L, H]
    if hidden_states.shape[0] != img_mask.shape[0]:
        hidden_states = hidden_states.transpose(0, 1).contiguous()

    if hidden_states.shape[1] != img_mask.shape[1]:
        hidden_states = hidden_states[:, :img_mask.shape[1]]

    hidden_states = hidden_states.to(dtype=torch.float32)  # 与参考实现对齐，float32 精度过 diffusion head
    img_hidden = hidden_states[img_mask]  # [num_img_tokens, H]

    # ── Cheers 两级 DiT Head: low → unmerge → hi_gate → high ──
    image_sizes = image_grid_thw[:, 1] * image_grid_thw[:, 2]
    compressed_sizes = image_sizes // 4
    _device = img_hidden.device

    # 计算 2D position ids (raw + compressed)
    h_ids_list, w_ids_list = [], []
    compressed_h_ids_list, compressed_w_ids_list = [], []
    for i in range(image_grid_thw.shape[0]):
        h_hat = image_grid_thw[i, 1].item()
        w_hat = image_grid_thw[i, 2].item()
        h_comp = h_hat // 2
        w_comp = w_hat // 2
        h_ids_list.append(
            torch.arange(h_hat, device=_device).repeat_interleave(w_hat)
        )
        w_ids_list.append(
            torch.arange(w_hat, device=_device).repeat(h_hat)
        )
        compressed_h_ids_list.append(
            torch.arange(h_comp, device=_device).repeat_interleave(w_comp)
        )
        compressed_w_ids_list.append(
            torch.arange(w_comp, device=_device).repeat(h_comp)
        )

    cur_2d_position_ids = (
        torch.cat(compressed_h_ids_list),
        torch.cat(compressed_w_ids_list),
    )

    # time embed (low): 每张图共享一个 time_emb
    orig_offsets = torch.cat([
        torch.tensor([0], device=_device),
        image_sizes.cumsum(dim=0)[:-1],
    ])
    indices = orig_offsets.repeat_interleave(compressed_sizes)
    compressed_gen_time_emb = model._gen_time_emb[0][indices]

    # Stage 1: diffusion_head_low
    img_hidden_states = model.diffusion_head_low(
        img_hidden, compressed_gen_time_emb, cur_2d_position_ids
    )

    # Unmerge (pixel unshuffle 的逆操作)
    img_hidden_splits = img_hidden_states.split(
        compressed_sizes.tolist(), dim=0
    )
    unmerged_list = []
    for i, img_h in enumerate(img_hidden_splits):
        h_hat = image_grid_thw[i, 1].item() // 2
        w_hat = image_grid_thw[i, 2].item() // 2
        h_orig = image_grid_thw[i, 1].item()
        w_orig = image_grid_thw[i, 2].item()
        dim = img_h.shape[-1]
        img_h = img_h.reshape(h_hat, w_hat, dim // 4, 2, 2)
        img_h = img_h.permute(0, 3, 1, 4, 2)
        img_h = img_h.reshape(h_orig * w_orig, dim // 4)
        unmerged_list.append(img_h)
    img_hidden_states = torch.cat(unmerged_list, dim=0)

    # HiGate: patch_embed_features block-major → raster order
    raster_patch_feats = model._un_merge_block_all(
        patch_embed_features, image_grid_thw
    )
    img_hidden_states = model.cheers_hi_gate(
        img_hidden_states, raster_patch_feats
    )

    # Stage 2: diffusion_head_high
    cur_2d_position_ids = (
        torch.cat(h_ids_list), torch.cat(w_ids_list)
    )
    img_hidden_states = model.diffusion_head_high(
        img_hidden_states, model._gen_time_emb[1], cur_2d_position_ids
    )
    eps = img_hidden_states

    # 清理 VL 模型的 hook 缓存 (TransfusionQwen3Model 不使用 hook)
    if hasattr(model, '_captured_hidden_states'):
        model._captured_hidden_states = None

    return eps.float()


# ═══════════════════════════════════════════════════════════════
#  完整采样
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def sample_images(
    model,
    tokenizer,
    prompts: List[str],
    H: int = 16,
    W: int = 16,
    num_steps: int = 25,
    shift: float = 3.0,
    device=None,
    guidance_scale: float = 1.0,
    negative_prompt: str = "",
    predict_x0: bool = False,
    dynamic_noise_scale: bool = False,
    dynamic_noise_ref_tokens: int = 256,
    dynamic_noise_base_scale: float = 1.0,
    scheduler_type: str = "euler",
):
    """
    Args:
        model: TransfusionQwen3VLModel (unwrapped)
        tokenizer: HuggingFace tokenizer
        prompts: list of text prompts
        H, W: patch grid size (e.g., 16x16 for 256x256 images with patch_size=16)
        num_steps: denoising steps
        shift: flow matching shift parameter (与训练一致)
        device: target device
        guidance_scale: CFG guidance scale (1.0 = no guidance)
        negative_prompt: negative prompt for CFG (empty string for unconditional)

    Returns:
        images: (B, 3, 2H*16, 2W*16) tensor in [0,1] (cheers pixel-space output)
    """
    if device is None:
        device = next(model.parameters()).device

    model.eval()
    # cheers 训练使用 x0 prediction，推理时必须对应 predict_x0=True
    predict_x0 = True

    latent_ch = 3 * 16 * 16  # 768 (pixel patches)

    # cheers: H, W 是 merged grid (LLM 序列的 image token 数 = H*W)
    # raw patch grid = 2H × 2W (spatial_merge_size=2)
    grid_thw = torch.tensor([[1, 2 * H, 2 * W]], device=device, dtype=torch.long)
    num_latent_tokens = 4 * H * W  # raw pixel patches

    # 初始化 scheduler
    scheduler = FlowMatchScheduler(
        num_train_timesteps=1000,
        num_inference_steps=num_steps,
        shift=shift,
        extra_one_step=True,
    )
    scheduler.set_timesteps(num_steps)
    timesteps = scheduler.timesteps

    # CFG: 是否启用 classifier-free guidance
    do_cfg = guidance_scale > 1.0

    all_latents = []
    for prompt in prompts:
        # ── 构造输入 ──
        input_ids = build_sampling_sequence(tokenizer, prompt, H, W)
        startend = build_sampling_startend(input_ids, device=device)
        position_ids = build_sampling_position_ids(input_ids, H, W, device=device)
        # CFG: 构造 uncond 输入 (negative prompt)
        if do_cfg:
            uncond_ids = build_sampling_sequence(
                tokenizer, negative_prompt, H, W
            )
            uncond_startend = build_sampling_startend(uncond_ids, device=device)
            uncond_position_ids = build_sampling_position_ids(uncond_ids, H, W, device=device)

        num_img_tokens = H * W

        # 初始化纯噪声 (cheers 用 raw 分辨率)
        noise_tokens = num_latent_tokens
        latents = torch.randn(noise_tokens, latent_ch, device=device, dtype=torch.float32)

        # Dynamic noise scale
        if dynamic_noise_scale:
            sigma_r = min(math.sqrt(num_img_tokens / dynamic_noise_ref_tokens) * dynamic_noise_base_scale, 4.0)
            latents = latents * sigma_r

        # ── 去噪循环 ──
        # DPM-Solver++ multistep needs history of x0 predictions
        x0_history = []  # stores (lambda_t, x0_pred) for multistep

        for step_idx, t in enumerate(timesteps):
            t_tensor = t.to(device).unsqueeze(0)  # [1]

            if do_cfg:
                # CFG: 分别预测 cond 和 uncond
                eps_cond = predict_eps(
                    model=model,
                    input_ids=input_ids,
                    latents=latents,
                    timesteps=t_tensor,
                    startend_row_indices=startend,
                    position_ids=position_ids,
                    image_grid_thw=grid_thw,
                )
                eps_uncond = predict_eps(
                    model=model,
                    input_ids=uncond_ids,
                    latents=latents,
                    timesteps=t_tensor,
                    startend_row_indices=uncond_startend,
                    position_ids=uncond_position_ids,
                    image_grid_thw=grid_thw,
                )
                # CFG guidance: eps = eps_uncond + guidance * (eps_cond - eps_uncond)
                eps = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
            else:
                eps = predict_eps(
                    model=model,
                    input_ids=input_ids,
                    latents=latents,
                    timesteps=t_tensor,
                    startend_row_indices=startend,
                    position_ids=position_ids,
                    image_grid_thw=grid_thw,
                )

            if scheduler_type == "euler":
                # Euler step (1st order)
                latents = scheduler.step(eps, t, latents, predict_x0=predict_x0)
            else:
                # DPM-Solver++ 2nd/3rd order
                # Convert eps to x0 prediction
                timestep_id = torch.argmin((scheduler.timesteps - t.cpu()).abs())
                sigma = scheduler.sigmas[timestep_id]
                if predict_x0:
                    x0_pred = eps  # model directly predicts x0
                else:
                    # eps-prediction: x0 = x_t - sigma * eps_pred (flow matching)
                    x0_pred = latents - sigma * eps

                # Get sigma_next
                if timestep_id + 1 >= len(scheduler.timesteps):
                    sigma_next = torch.tensor(0.0)
                else:
                    sigma_next = scheduler.sigmas[timestep_id + 1]

                # Log-lambda parameterization: lambda = log(alpha/sigma) = log((1-sigma)/sigma)
                eps_safe = 1e-8
                lam = torch.log((1 - sigma).clamp(min=eps_safe) / sigma.clamp(min=eps_safe))
                lam_next = torch.log((1 - sigma_next).clamp(min=eps_safe) / sigma_next.clamp(min=eps_safe))
                h = lam_next - lam

                x0_history.append((lam.item(), x0_pred))

                order = 2 if scheduler_type == "dpm2" else 3
                # Effective order for this step (limited by available history)
                eff_order = min(order, len(x0_history))

                if eff_order == 1:
                    # 1st order: x_{t-1} = (1-sigma_next)*x0 + sigma_next * (x_t - (1-sigma)*x0) / sigma
                    latents = (1 - sigma_next) * x0_pred + \
                        sigma_next * (latents - (1 - sigma) * x0_pred) / sigma.clamp(min=eps_safe)
                elif eff_order == 2:
                    # DPM-Solver++ 2nd order multistep
                    lam_prev, x0_prev = x0_history[-2]
                    h_prev = lam.item() - lam_prev
                    r = h.item() / h_prev if h_prev != 0 else 0.0
                    D0 = x0_pred
                    D1 = (1.0 / (2.0 * r)) * (x0_pred - x0_prev)
                    x0_corrected = D0 + D1
                    latents = (1 - sigma_next) * x0_corrected + \
                        sigma_next * (latents - (1 - sigma) * x0_pred) / sigma.clamp(min=eps_safe)
                else:
                    # DPM-Solver++ 3rd order multistep
                    lam_2, x0_2 = x0_history[-2]
                    lam_3, x0_3 = x0_history[-3]
                    h_1 = lam.item() - lam_2
                    h_2 = lam_2 - lam_3
                    r1 = h.item() / h_1 if h_1 != 0 else 0.0
                    r2 = h_1 / h_2 if h_2 != 0 else 0.0
                    D0 = x0_pred
                    D1_0 = (1.0 / r1) * (x0_pred - x0_2)
                    D1_1 = (1.0 / r2) * (x0_2 - x0_3)
                    D1 = D1_0 + (r1 / (r1 + r2)) * (D1_0 - D1_1)
                    D2 = (1.0 / (r1 + r2)) * (D1_0 - D1_1)
                    x0_corrected = D0 + D1 + D2
                    latents = (1 - sigma_next) * x0_corrected + \
                        sigma_next * (latents - (1 - sigma) * x0_pred) / sigma.clamp(min=eps_safe)

                # Keep history bounded
                if len(x0_history) > 3:
                    x0_history.pop(0)

            if step_idx % 5 == 0 or step_idx == len(timesteps) - 1:
                logger.info(f"[denoise] step {step_idx}/{len(timesteps)} t={t:.1f} | "
                            f"latents: mean={latents.mean():.4f} std={latents.std():.4f} | "
                            f"eps: mean={eps.mean():.4f} std={eps.std():.4f}")

        all_latents.append(latents)

    # 拼接所有样本的 latents
    all_latents = torch.cat(all_latents, dim=0)  # [B*H*W, latent_ch]

    logger.info(f"[sampling debug] raw latents: mean={all_latents.mean():.4f}, std={all_latents.std():.4f}, "
                f"min={all_latents.min():.4f}, max={all_latents.max():.4f}")

    # Cheers: latents 已在 pixel 空间 (normalized by mean=0.5, std=0.5)，直接 reshape 回图像

    # ── 解码 ──
    # Cheers: latents [B*4*H*W, 768] → pixel images [B, 3, 2H*16, 2W*16]
    raw_H, raw_W = 2 * H, 2 * W
    tokens_per_image = raw_H * raw_W
    num_samples = len(prompts)
    img_list = []
    for i in range(num_samples):
        z = all_latents[i * tokens_per_image: (i + 1) * tokens_per_image]
        z = z.reshape(raw_H, raw_W, 3, 16, 16)
        z = z.permute(2, 0, 3, 1, 4).reshape(3, raw_H * 16, raw_W * 16)
        z = z * 0.5 + 0.5  # 反归一化 (processor mean=0.5, std=0.5)
        img_list.append(z.unsqueeze(0))
    images = torch.cat(img_list, dim=0).clamp(0, 1)
    return images


# ═══════════════════════════════════════════════════════════════
#  便捷入口: 训练中定期调用 (直接用训练 batch 数据)
# ═══════════════════════════════════════════════════════════════

def extract_prompts_from_batch(input_ids, tokenizer, num_vis=4):
    """
    从训练 batch 的 input_ids 中提取文本 prompt（仅用户内容部分）。

    训练格式:
        <|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<BOI>...

    本函数提取 {content} 部分（不含 chat template 标记），
    避免与 build_sampling_sequence 的 template 重复嵌套。

    返回:
        prompts: List[str] — 解码后的文本（用于日志/可视化）
        prompt_token_ids: List[List[int]] — 原始 token id 列表（用于 build_sampling_sequence，
                          避免 BPE 重编码导致的 token 差异）

    对 packed 序列 (可能包含多个样本), 找到每个 BOI 前的文字段并 decode。
    返回最多 num_vis 个 prompt。
    """
    prompts = []
    prompt_token_ids = []
    # 只取第一行 (packed row)
    ids = input_ids[0].tolist()

    boi_positions = [i for i, x in enumerate(ids) if x == BOI_ID]
    seg_start = 0
    for boi_pos in boi_positions:
        if len(prompts) >= num_vis:
            break
        # 从 seg_start 到 boi_pos 之间的 token 就是文本区域
        text_region = ids[seg_start:boi_pos]

        # 精确提取用户内容: 跳过 <|im_start|>user\n 和 <|im_end|>\n<|im_start|>assistant\n
        # 找到 text_region 中第一个 IM_START + user + \n 之后的位置
        content_start = 0
        content_end = len(text_region)

        # 在 text_region 中查找 <|im_start|> (IM_START_ID=151644)
        # 第一个 <|im_start|> 后面跟 user\n, 内容从 user\n 之后开始
        for k, tok in enumerate(text_region):
            if tok == IM_START_ID:
                # 跳过 <|im_start|>, user, \n
                # 找到下一个 \n (user\n 的 \n)
                # Qwen3 tokenizer 的 \n token id
                nl_id = tokenizer.encode("\n", add_special_tokens=False)[0] if hasattr(tokenizer, 'encode') else None
                if nl_id is not None:
                    for m in range(k + 1, len(text_region)):
                        if text_region[m] == nl_id:
                            content_start = m + 1
                            break
                break

        # 内容到 <|im_end|> 结束
        for k in range(content_start, len(text_region)):
            if text_region[k] == IM_END_ID:
                content_end = k
                break

        content_ids = text_region[content_start:content_end]
        if content_ids:
            if hasattr(tokenizer, 'decode'):
                prompt = tokenizer.decode(content_ids, skip_special_tokens=True).strip()
            else:
                prompt = tokenizer.detokenize(content_ids).strip()
            if prompt:
                prompts.append(prompt)
                prompt_token_ids.append(content_ids)
        # 跳过当前图像块: 找到 EOI 后面
        eoi_pos = None
        for j in range(boi_pos, len(ids)):
            if ids[j] == EOI_ID:
                eoi_pos = j
                break
        if eoi_pos is not None:
            seg_start = eoi_pos + 1
            # 跳过 EOS
            if seg_start < len(ids) and ids[seg_start] == EOS_ID:
                seg_start += 1
        else:
            break
    return prompts, prompt_token_ids


@torch.no_grad()
def get_original_images(model, pixel_values, image_grid_thw, device, num_vis=4):
    """
    重建原图用于 TensorBoard 可视化 (cheers pixel 空间)。

    pixel_values → 反 patchify → 原始图像（保持原始宽高比）。

    Returns:
        original_images: list of [1, 3, H_px, W_px] in [0, 1], 或 None
        grids: [(T, H, W), ...] 每个图像的 patch grid
    """
    if pixel_values is None or image_grid_thw is None:
        return None, []

    pixel_values = pixel_values.to(device)
    image_grid_thw = image_grid_thw.to(device)

    img_list = []
    grids = []
    num_images = image_grid_thw.shape[0]

    for i in range(min(num_images, num_vis)):
        T = int(image_grid_thw[i, 0])
        H = int(image_grid_thw[i, 1])
        W = int(image_grid_thw[i, 2])
        grids.append((T, H, W))

        # cheers: 从 pixel_values 反 patchify 回原图
        try:
            _vm = getattr(model, 'vision_model', None)
            _pe = getattr(_vm, 'patch_embed', None)
            merge_size = getattr(_vm, 'spatial_merge_size', 2)
            patch_size = getattr(_pe, 'patch_size', 16)
            temporal_ps = getattr(_pe, 'temporal_patch_size', 2)
            img = _pixel_values_to_image(
                pixel_values, image_grid_thw, image_idx=i,
                patch_size=patch_size, temporal_patch_size=temporal_ps,
                merge_size=merge_size, in_channels=3,
            ).to(device)  # [1, 3, H*P, W*P]

            logger.info(f"[original] image {i}: shape={img.shape}, "
                        f"mean={img.float().mean():.4f}, range=[{img.min():.3f}, {img.max():.3f}]")
        except Exception as e:
            logger.warning(f"[original] Failed to recover image {i}: {e}")
            import traceback; traceback.print_exc()
            continue

        img = img.clamp(0, 1)
        img_list.append(img)

    if not img_list:
        return None, grids
    # 返回图片列表（不同图片可能有不同分辨率），不做 cat
    return img_list, grids



def sample_and_log_from_batch(
    model,
    tokenizer,
    batch: dict,
    tb_writer,
    iteration: int,
    num_vis: int = 4,
    num_steps: int = 25,
    shift: float = 3.0,
    guidance_scale: float = 1.0,
    predict_x0: bool = False,
):
    """
    直接用训练 batch 数据进行可视化 (cheers):
      1. pixel_values → 反 patchify → 原图
      2. 从 input_ids 提取 text prompt → 去噪采样 → pixel 解码 → 生成图
      3. 两者一起写入 TensorBoard

    Args:
        model: TransfusionQwen3VLModel (unwrapped)
        tokenizer: tokenizer
        batch: 训练 data_batch dict
        tb_writer: TensorBoard SummaryWriter
        iteration: 当前训练步数
        num_vis: 可视化图片数量
        num_steps: 去噪步数
        shift: flow matching shift
    """
    if tb_writer is None:
        return

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    try:
        input_ids = batch["input_ids"]
        pixel_values = batch.get("pixel_values")
        image_grid_thw = batch.get("image_grid_thw")

        # ── 1. 原图: pixel_values → 反 patchify ──
        original_images, grids = get_original_images(
            model, pixel_values, image_grid_thw, device, num_vis=num_vis,
        )
        if original_images is not None:
            # 不同分辨率的图片列表，逐张写 TensorBoard
            for i, img in enumerate(original_images):
                tb_writer.add_image(f"samples/original_{i}", img[0] if img.dim() == 4 else img, iteration)

        # ── 2. 提取 text prompt ──
        prompts, prompt_token_ids = extract_prompts_from_batch(input_ids, tokenizer, num_vis=num_vis)
        if not prompts:
            logger.warning("No prompts extracted from batch, skipping generation")
            return

        for i, prompt in enumerate(prompts):
            tb_writer.add_text(f"samples/prompt_{i}", prompt, iteration)

        # ── 3. 生成图: 用相同 prompt 去噪采样 → pixel 解码 ──
        # 确定每个 prompt 对应的 H, W (从 grid 信息获取)
        # 使用原始 token ids (而非解码后重编码) 避免 BPE 边界差异
        for i, prompt in enumerate(prompts):
            if i < len(grids):
                T, H, W = grids[i]
            else:
                H, W = 16, 16  # fallback

            # 优先使用原始 token ids，避免 decode→re-encode 的 BPE 差异
            raw_ids = prompt_token_ids[i] if i < len(prompt_token_ids) else prompt
            gen_images = sample_images(
                model=model,
                tokenizer=tokenizer,
                prompts=[raw_ids],
                H=H, W=W,
                num_steps=num_steps,
                shift=shift,
                device=device,
                guidance_scale=guidance_scale,
                predict_x0=predict_x0,
            )
            if gen_images is not None and gen_images.dim() == 4:
                logger.info(f"[sample_and_log] generated image {i}: shape={gen_images.shape}, "
                            f"dtype={gen_images.dtype}, "
                            f"mean={gen_images[0].float().mean():.4f}, "
                            f"min={gen_images[0].min():.4f}, max={gen_images[0].max():.4f}")
                tb_writer.add_image(f"samples/generated_{i}", gen_images[0], iteration)

        tb_writer.flush()
        logger.info(f"Logged {len(prompts)} original + generated images to TensorBoard at iter {iteration}")

    except Exception as e:
        logger.error(f"Sampling from batch failed at iteration {iteration}: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if was_training:
            model.train()
