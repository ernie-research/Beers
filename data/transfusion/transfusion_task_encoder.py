"""
多模态任务编码模块 (Task Encoder)

该模块负责将清洗后的 RawMultimodalSample 编码为 Transfusion 训练所需的
Tensor 格式，包括图像/视频特征处理、Token 序列构建、Attention Mask 生成等。

主要组件:
    - TransfusionTaskSample: 编码后的样本数据结构
    - TransfusionTaskBatch: 编码后的批次数据结构
    - TransfusionTaskEncoder: 主任务编码器，实现从样本到批次的转换流程
    - 辅助函数: 序列掩码构建、视觉特征处理、样本打包 (Packing) 等

注意:
    同一 micro batch 中只允许单一模态的数据 (纯文本 / 理解 / 生成)。
    batch() 函数会验证这一约束，如果发现混合模态会抛出 ValueError。
    确保数据采样配置正确，每个 batch 只包含同一种 task_type 的样本。
"""

import dataclasses
import bisect
import inspect
import json
import logging
import math
import os
import random
import re
import types
from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional
import numpy as np
import torch
from PIL import Image, ImageFilter
from megatron.energon import Batch, DefaultTaskEncoder
from megatron.energon.task_encoder.cooking import Cooker
from megatron.energon.task_encoder.base import stateless
from megatron.energon.wrappers import SkipSample
from megatron.bridge.training.utils.visual_inputs import Qwen2_5_VLVisualInputs
from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils import get_rope_index

from data.transfusion.transfusion_data_cooker import cook_multimodal_sample, RawMultimodalSample

logger = logging.getLogger(__name__)
_COOKER_SUPPORTS_GEN_NATIVE_LIMIT = "gen_max_native_pixels" in inspect.signature(
    cook_multimodal_sample
).parameters


def _install_skip_tolerant_buffer_restore() -> None:
    """Drop only invalid samples when Energon restores an intermediate buffer.

    Energon catches ``SkipSample`` while iterating a ``MapDataset``, but its
    ``SavableSampleBuffer.worker_start`` path restores buffered keys without the
    same exception handler.  A changed data filter or a fixed template can make
    one old buffered key invalid, which otherwise kills the whole DataLoader
    worker during resume.  The valid keys are still restored in their original
    order; only keys that are explicitly skipped by the task encoder are lost.
    """
    try:
        from megatron.energon.wrappers.buffer import SavableSampleBuffer
    except Exception:
        # Keep import-time compatibility with environments that provide a
        # reduced Energon installation for tooling/tests.
        return

    if getattr(SavableSampleBuffer.worker_start, "_cheers_skip_tolerant", False):
        return

    def clear_pending_generator_restore(dataset, worker_id: int, seen=None):
        """Forget a partially yielded map-generator sample after it was skipped."""
        if dataset is None:
            return
        if seen is None:
            seen = set()
        marker = id(dataset)
        if marker in seen:
            return
        seen.add(marker)

        keys = getattr(dataset, "_generator_sample_keys", None)
        offsets = getattr(dataset, "_generator_offsets", None)
        if (
            isinstance(keys, list)
            and isinstance(offsets, list)
            and worker_id < len(keys)
            and worker_id < len(offsets)
        ):
            keys[worker_id] = None
            offsets[worker_id] = None

        clear_pending_generator_restore(
            getattr(dataset, "dataset", None), worker_id, seen
        )

    def worker_start(self):
        # Match Energon's cleanup for buffers belonging to other workers.
        for i in range(self.worker_config.num_workers):
            if i != self._rank_id:
                self._buffer[i].clear()
                self._restore_keys[i].clear()

        if self._restore_pending:
            assert len(self._buffer[self._rank_id]) == 0
            self._restore_pending = False
            restore_keys = self._restore_keys[self._rank_id]
            restored_samples = []
            restored_keys = []
            skipped = 0
            for restore_key in restore_keys:
                if restore_key is None:
                    skipped += 1
                    continue
                try:
                    restored_samples.append(self.restore_sample(restore_key))
                    restored_keys.append(restore_key)
                except SkipSample:
                    skipped += 1

            # Keep the key/sample lists paired.  The original implementation
            # assumes this invariant when it computes buffer length and saves
            # the next dataloader checkpoint.
            self._buffer[self._rank_id] = restored_samples
            self._restore_keys[self._rank_id] = restored_keys
            if skipped:
                # ``encode_sample`` is a generator.  If a dropped restore key
                # was its in-flight sample, restarting from the underlying
                # iterator is the only valid way to continue; otherwise the
                # next ``MapDataset.__iter__`` call would retry the same key.
                clear_pending_generator_restore(
                    getattr(self, "dataset", None), self._rank_id
                )
                logger.warning(
                    "[Energon] dropped %d invalid restored buffer sample(s) "
                    "after a data-pipeline change",
                    skipped,
                )

        assert len(self._buffer[self._rank_id]) == len(
            self._restore_keys[self._rank_id]
        )

    worker_start._cheers_skip_tolerant = True
    SavableSampleBuffer.worker_start = worker_start


_install_skip_tolerant_buffer_restore()


def _build_next_token_targets(
    input_ids: np.ndarray,
    token_loss_mask: np.ndarray,
    pad_id: int,
) -> np.ndarray:
    """Build shifted labels using the role mask of the target token."""
    token_loss_mask = np.asarray(token_loss_mask)
    if input_ids.ndim != 1 or token_loss_mask.shape != input_ids.shape:
        raise ValueError(
            f"input_ids/loss_mask shape mismatch: "
            f"{input_ids.shape} vs {token_loss_mask.shape}"
        )

    targets = np.full_like(input_ids, pad_id)
    if input_ids.size > 1:
        targets[:-1] = np.where(
            token_loss_mask[1:] != 0,
            input_ids[1:],
            pad_id,
        )
    return targets


# 检测文本是否已包含对话模板
_HAS_CHAT_TEMPLATE = re.compile(r'<\|im_start\|>')


def _has_chat_template(text_fragments):
    """检测 text_fragments 中是否已包含对话模板标记"""
    return any(
        isinstance(frag, str) and _HAS_CHAT_TEMPLATE.search(frag)
        for frag in text_fragments
    )


def create_sample_startend_row_indices(
    input_ids, img_start_id, img_end_id, bidirectional=True
):
    """
    为单个样本构造 FlashMask 的 startend_row_indices。

    Args:
        input_ids: [L] 的 token ids
        img_start_id: <image_start> token id
        img_end_id: <image_end> token id
        bidirectional (bool):
            True  -> 修改 UTE，使图像列对图像行可见 (双向)。用于生成任务。
            False -> 不修改 UTE，保持初始化的 Causal 状态 (单向)。用于理解任务。

    Returns:
        cond_startend_row_indices: [1, L, 2] 条件 attention 的 (LTS, UTE)
    """
    L = len(input_ids)
    device = input_ids.device

    # === 1. 初始化: 标准 Causal Attention ===
    # LTS (Lower Triangle Start) = L: 下三角全可见 (不Mask)
    # UTE (Upper Triangle End) = col_idx: 上三角全Mask (只保留对角线及以下)
    col_idx = torch.arange(L, device=device, dtype=torch.int32)  # [L]

    # NOTE: 仅倒数第 2 token需要看见前面所有 token，预测最后一个 token
    cond_LTS = torch.full((L,), max(L - 1, 0), device=device, dtype=torch.int32)
    cond_UTE = col_idx.clone()

    # === 2. 找到图像区域并修改 ===
    starts = (input_ids == img_start_id).nonzero(as_tuple=True)[0]
    ends = (input_ids == img_end_id).nonzero(as_tuple=True)[0]

    min_len = min(len(starts), len(ends))

    for k in range(min_len):
        s, e = starts[k], ends[k] # 由于 timestep 存在
        # s: <boi> index, e: <eoi> index
        # Image Patch range: s+1 到 e-1 (包含)

        # --- 处理图像内部双向注意力 ---
        # 对应 Dense: mask[s+1:e, s+1:e] = 1
        # 逻辑: 图像 Patch 列 (s+1 .. e-1) 可以被 图像 Patch 行 (s+1 .. e-1) 看到
        # FlashMask: 修改 UTE。对于 Patch 列 j，设置 UTE = s+1。
        # 效果: 行 i < s+1 (文本) 不可见; 行 i >= s+1 (图像内部+未来) 可见。
        # NOTE: 多了 timestep
        if bidirectional:
            patch_cols_mask = (col_idx > s + 1) & (col_idx < e)
            if patch_cols_mask.any():
                # 修改 UTE：让这些列在 s+1 行就能被看到 -> 形成双向块
                patch_start_idx = (s + 2).int()
                cond_UTE[patch_cols_mask] = patch_start_idx

    # === 3. 格式封装 ===
    cond_startend_row_indices = torch.stack([cond_LTS, cond_UTE], dim=-1).unsqueeze(0)

    return cond_startend_row_indices


def _degrade_image(img, op: str, param: float, smooth_edge: float):
    """对一张 RGB PIL 图施加一种退化 (编辑退化增广用)。

    blur   - 高斯模糊, param = sigma (像素)
    lowres - 缩小 param 倍再放大回原尺寸 (低分辨率放大的糊)
    smooth - 保边磨皮: 梯度弱处 (皮肤/墙面纹理) 换成高斯模糊结果, 强边缘保留;
             param = 模糊 sigma, smooth_edge = 完全保留原图所需的梯度幅值 (0-255)
    """
    if op == "blur":
        return img.filter(ImageFilter.GaussianBlur(param))
    if op == "lowres":
        w, h = img.size
        small = img.resize((max(1, round(w / param)), max(1, round(h / param))), Image.Resampling.BICUBIC)
        return small.resize((w, h), Image.Resampling.BICUBIC)
    if op == "smooth":
        arr = np.asarray(img, dtype=np.float32)
        blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(param)), dtype=np.float32)
        gray = np.asarray(img.convert("L").filter(ImageFilter.GaussianBlur(1.0)), dtype=np.float32)
        gy, gx = np.gradient(gray)
        keep = np.clip(np.hypot(gx, gy) / smooth_edge, 0.0, 1.0)[..., None]
        return Image.fromarray(np.clip(arr * keep + blurred * (1.0 - keep), 0, 255).astype(np.uint8))
    raise ValueError(f"Unknown degrade op: {op!r}")


def _center_crop_square(img):
    """将 PIL Image center crop 成正方形。"""
    w, h = img.size
    if w == h:
        return img
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return img.crop((left, top, left + side, top + side))


def process_vision(
    processor,
    images,
    videos,
    fps=None,
    model_version: str = "qwen-vl",
    min_pixels=None,
    max_pixels=None,
    square_crop: bool = False,
):
    """
    Minimal vision preprocessing wrapper using the provided processor (e.g., HF AutoProcessor).
    images: List[PIL.Image.Image] (already loaded from local storage)
    """
    if images is not None:
        # 极小尺寸图片（宽或高<=4）会导致 infer_channel_dimension_format 误判通道维度，直接跳过
        if any(min(img.size) <= 4 for img in images):
            raise SkipSample()
        if square_crop:
            images = [_center_crop_square(img) for img in images]
        kwargs = {}
        if min_pixels is not None:
            kwargs["min_pixels"] = min_pixels
        if max_pixels is not None:
            kwargs["max_pixels"] = max_pixels
        image_inputs = processor(images=images, videos=None, return_tensors="pt", **kwargs)
        image_grid_thw = image_inputs.get("image_grid_thw", None)
    else:
        image_inputs = {}
        image_grid_thw = None

    if videos is not None:
        videos_inputs = processor(images=None, videos=videos, return_tensors="pt")
        video_grid_thw = videos_inputs.get("video_grid_thw", None)
    else:
        videos_inputs = {}
        video_grid_thw = None
    return {
        "image_inputs": image_inputs,
        "image_grid_thw": image_grid_thw,
        "video_inputs": videos_inputs,
        "video_grid_thw": video_grid_thw,
    }


def _resolve_hf_mm_token_ids(hf_tokenizer):
    """Resolve HF tokenizer ids for Qwen3-VL special tokens."""

    def _get(token_str: str, default_id: int) -> int:
        token_attr = getattr(hf_tokenizer, f"{token_str.strip('<>|')}_token_id", None)
        if token_attr is not None:
            return int(token_attr)
        try:
            return int(hf_tokenizer.convert_tokens_to_ids(token_str))
        except Exception:
            return default_id

    # Qwen3-VL vision tokens
    image_id = _get("<|image_pad|>", 151655)
    video_id = _get("<|video_pad|>", 151656)
    image_start_id = _get("<|vision_start|>", 151652)
    image_end_id = _get("<|vision_end|>", 151653)
    video_start_id = _get("<|vision_start|>", 151652)
    video_end_id = _get("<|vision_end|>", 151653)
    time_id = _get("<time_token>", 151661)

    # Qwen3-VL chat template tokens: 
    # <|im_start|>user\n{text}<|im_end|>\n
    # <|im_start|>assistant\n
    im_start_id = _get("<|im_start|>", 151644)
    im_end_id = _get("<|im_end|>", 151645)
    nl_ids = hf_tokenizer.encode("\n", add_special_tokens=False)
    user_ids = hf_tokenizer.encode("user", add_special_tokens=False)
    assistant_ids = hf_tokenizer.encode("assistant", add_special_tokens=False)

    # pad token id
    pad_id = hf_tokenizer.pad_token_id

    return (image_id, video_id, image_start_id, image_end_id, video_start_id, video_end_id, time_id,
            im_start_id, im_end_id, nl_ids, user_ids, assistant_ids, pad_id)


def search_for_fit(numbers: List[int], capacity: int) -> int:
    """Finds index of largest number that fits into knapsack with given capacity."""
    index = bisect.bisect(numbers, capacity)
    return -1 if index == 0 else (index - 1)


def greedy_knapsack(item_sizes: List[int], samples: List, max_capacity: int) -> List:
    """Greedy algorithm with binary search for the knapsack problem.

    Pack as many samples as possible given a maximum capacity and capacities of individual samples.
    Used if sequence packing is enabled.

    Args:
        item_sizes: List of sample sizes
        samples: List of samples
        max_capacity: Maximum sequence length for packing

    Returns:
        List of packed sample groups
    """
    assert len(item_sizes) == len(samples), "sample lengths and samples must have same length."

    knapsacks = []

    if len(item_sizes) == 0:
        return knapsacks

    # Sort sample lengths and samples together.
    sorted_item_sizes, sorted_samples = zip(*sorted(zip(item_sizes, samples), key=lambda x: x[0]))
    sorted_item_sizes = list(sorted_item_sizes)
    sorted_samples = list(sorted_samples)

    # Check if all samples fit in knapsack capacity.
    if sorted_item_sizes[-1] > max_capacity:
        raise ValueError(
            f"knapsack: A sample is larger {sorted_item_sizes[-1]} than max_sequence_length {max_capacity}."
        )

    while sorted_item_sizes:
        current_knapsack = []
        remaining_capacity = max_capacity

        while True:
            idx = search_for_fit(sorted_item_sizes, remaining_capacity)
            if idx == -1:
                break  # Can't fit more samples.

            remaining_capacity -= sorted_item_sizes[idx]

            sorted_item_sizes.pop(idx)
            sample = sorted_samples.pop(idx)
            current_knapsack.append(sample)

        knapsacks.append(current_knapsack)

    return knapsacks


class TaskType(IntEnum):
    """Task Type"""

    UNDERSTANDING = 0
    GENERATION = 1
    EDITING = 2
    TEXT = 3
    MESSAGE = 4
    SFT_TEXT = 5
    SFT_IMAGE_UND = 6
    # T2I 样本在线构造的 masked I2I: 目标图随机 mask + 噪声填充作参考图, 走编辑布局
    MASKED_I2I = 7
    # 图文交错生成: assistant 输出同时含文本和图像, 文本算 CE, 生成图算 diffusion
    INTERLEAVED = 9

    @classmethod
    def from_str(cls, s: str) -> "TaskType":
        """map str to enum"""
        mapping = {
            "understanding": cls.UNDERSTANDING,
            "generation": cls.GENERATION,
            "editing": cls.EDITING,
            "text": cls.TEXT,
            "message": cls.MESSAGE,
            "sft_text": cls.SFT_TEXT,
            "sft_image_und": cls.SFT_IMAGE_UND,
            "masked_i2i": cls.MASKED_I2I,
            "interleaved": cls.INTERLEAVED,
        }
        if s not in mapping:
            raise ValueError(f"Unknown task type: {s}")
        return mapping[s]


@dataclass
class TransfusionTaskSample:
    """Encoded Sample Format For Transfusion"""

    __key__: str
    __subflavors__: Dict

    # 用于 packing 时分类隔离
    task_type: str

    imgs: List[torch.Tensor]
    videos: List[torch.Tensor]

    image_thw_grids: List[torch.Tensor]
    image_input_mask: torch.Tensor
    video_input_mask: torch.Tensor
    text: torch.Tensor
    target: torch.Tensor
    total_len: int

    # 💥 Transfusion 专属掩码
    total_img_und_mask: torch.Tensor  # 用于区分 input ids image token 中的 understand image token
    image_generate_mask: torch.Tensor  # 用于区分 vit vision_embeds 中的 generate image token
    image_understand_mask: torch.Tensor  # 用于区分 merged_vision_embeds 中的 und./ref. image token
    image_gen_seq_lens: List[int]

    # 3-channel M-RoPE position_ids: (3, L), 生成数据在 encode 时构造, 理解/纯文数据调 get_rope_index
    position_ids: torch.Tensor = None

    # FlashMask startend_row_indices: (1, L, 2), 单个样本的 attention mask
    # [0, :, 0] = LTS (Lower Triangle Start), [0, :, 1] = UTE (Upper Triangle End)
    cond_startend_row_indices: torch.Tensor = None  # 条件 attention

    # Cheers 编辑模式: 与 image_gen_seq_lens 一一对齐的逐图 (逐 copy) 布尔标记。
    # True  = noise copy (diffusion 目标, 采样随机 timestep/sigma)
    # False = clean copy 或参考图 (sigma=0, 不加噪)
    cheers_noise_flags: List[bool] = None

    # 可选的逐 raw token diffusion loss 权重, 与 image_gen_seq_lens 全长 (所有 copy) 对齐。
    # None 表示全 1。masked_i2i 用它把 loss 集中在 mask 区域。
    diff_loss_token_weight: torch.Tensor = None

    # Packing 时各子样本的 token 长度 (用于 sample-level loss averaging)
    packed_sample_lens: List[int] = None  # [num_packed_samples], e.g. [1200, 800]

    # Energon 用它从 checkpoint 精确重建 shuffle/packing buffer。
    # encode_sample 会先复制原始样本的 key，随后各 wrapper 再逐层追加自身索引。
    __restore_key__: tuple = ()


@dataclass
class TransfusionTaskBatch(Batch):  # 👈 改名了
    """Encoded Batch Format For Transfusion"""

    __keys__: List[str]
    __subflavors__: List[Dict]
    pixel_values: torch.Tensor
    pixel_values_videos: torch.Tensor
    image_grid_thw: torch.Tensor
    video_grid_thw: torch.Tensor
    image_input_mask: torch.Tensor
    video_input_mask: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    position_ids: torch.Tensor
    labels: torch.Tensor
    loss_mask: torch.Tensor

    total_img_und_mask: torch.Tensor = None  # 用于区分 input ids image token 中的 understand image token
    image_generate_mask: torch.Tensor = None  # 用于区分 vision_embeds 中的 generate image token
    image_understand_mask: torch.Tensor = None  # 用于区分 merged_vision_embeds 中的 und./ref. image token
    image_gen_seq_lens: torch.Tensor = None
    max_image_gen_seq_len: int = 0  # CPU collate 阶段计算，避免 head 内 GPU->CPU 同步
    num_gen_images_per_sample: torch.Tensor = None  # [B] 每个 sample 贡献的生成图数量
    startend_row_indices: torch.Tensor = None
    task_type: torch.Tensor = None

    # Cheers 编辑模式: 与 image_gen_seq_lens 一一对齐的逐 copy 布尔标记 (拼接所有样本)
    # True = noise copy (采样随机 timestep/sigma); False = clean copy/参考图 (sigma=0)
    cheers_noise_flags: torch.Tensor = None  # [num_gen_images] bool

    # 逐 raw token diffusion loss 权重 [sum(image_gen_seq_lens)] float; None = 全 1
    diff_loss_token_weight: torch.Tensor = None

    # Packing 时各子样本的 token 长度 (用于 sample-level loss averaging)
    # [B, max_num_samples], padding 用 0 填充
    packed_sample_lens: torch.Tensor = None

    # 统计信息 (用于 TensorBoard 记录)
    num_images: int = 0  # batch 中的图片总数
    num_gen_images: int = 0  # 生成任务的图片数量
    num_und_images: int = 0  # 理解任务的图片数量
    num_edit_images: int = 0  # 编辑任务的图片数量

    # 不同模态的训练行数统计 (用于 TensorBoard 记录)
    # 注意: 有 packing 时一行可能包含多个样本，此处统计的是 batch 行数
    num_text_rows: int = 0  # 纯文本行数
    num_und_rows: int = 0  # 理解任务行数
    num_gen_rows: int = 0  # 生成任务行数
    num_edit_rows: int = 0  # 编辑任务行数


class TransfusionTaskEncoder(
    DefaultTaskEncoder[RawMultimodalSample, TransfusionTaskSample, TransfusionTaskBatch, dict]
):
    """A simple task encoder for Transfusion."""

    cookers = [Cooker(cook_multimodal_sample)]

    @stateless
    def cook_crude_sample(self, sample):
        """Cook crude samples while forwarding generation-only source limits.

        The base implementation calls ``Cooker.cook(sample)`` directly, which
        cannot carry task-encoder configuration into the shared dispatcher.
        Keeping this override on the task-encoder instance makes the setting
        safe for multiple data streams and worker processes.
        """
        if not isinstance(sample, dict):
            return sample

        for cooker in self.cookers:
            if cooker.is_match(sample):
                # Keep rolling deployments compatible with an older cooker
                # module that still exposes ``cook_multimodal_sample(sample)``.
                # Once both files are synchronized, the limit is enforced
                # before image RGB decoding; the encoder check remains as a
                # second guard for already-cooked samples.
                if _COOKER_SUPPORTS_GEN_NATIVE_LIMIT:
                    return cook_multimodal_sample(
                        sample,
                        gen_max_native_pixels=self.gen_max_native_pixels,
                    )
                return cook_multimodal_sample(sample)

        raise NotImplementedError(
            "You are using crude samples but not providing a matching cooker."
        )

    def __init__(
        self,
        tokenizer,
        image_processor,
        temporal_patch_size: int = 2,
        spatial_merge_size: int = 2,
        patch_size: int = 14,
        max_padding_length: int = 8192,
        min_pixels: int = 200704,
        max_pixels: int = 1003520,
        gen_min_pixels: int = None,
        gen_max_pixels: int = None,
        gen_max_native_pixels: int = None,
        und_min_pixels: int = None,
        und_max_pixels: int = None,
        # 图文交错生成的像素范围; 未设置时沿用生成范围。单条有多张生成图且每张
        # 要 noise+clean 两份 token, 通常需要比 T2I 更小的上限才能放进 seq_length。
        interleaved_min_pixels: int = None,
        interleaved_max_pixels: int = None,
        packing_seq_length: int = 8192,
        cfg_drop_rate: float = 0.1,
        editing_cfg_drop_rate: float = 0.0,
        square_crop: bool = False,
        enable_und_bidirection: bool = False,
        editing_encode_type: str = "cheers",  # 编辑任务参考图编码方式: 仅支持 "cheers"
        sft_chat_template_path: str = None,  # SFT 纯文本 (sft_text) jinja 模板路径，None=用默认 qwen3 模板
        vl_chat_template_path: str = None,  # SFT 多模态理解 (sft_image_und) jinja 模板路径，None=用默认 Qwen3-VL 模板
        enable_think: bool = False,  # 是否将 reasoning_content 注入 <think> 块；False 时丢弃思考链
        batch_schedule: dict = None,
        batch_schedule_strict: bool = True,
        buffer_prefill_batches: int = 8,  # 启动前按模态权重预填充的总 batch 数；0 表示关闭
        enable_generation_instruction: bool = True,
        # 非 None 时, 本流把所有 generation 样本在线转成对应的 I2I 任务:
        #   "masked_i2i" (由 data_streams 中的同名流开启)
        i2i_stream: str = None,
        masked_i2i_config: dict = None,  # 见 _parse_masked_i2i_config
        # True: 编辑布局中, 位于样本末尾 (其后无任何文本/图像) 的生成图只保留 noise 块,
        # 省掉没有后文消费的 clean 块 (与单轮编辑推理一致)。影响 editing 与 masked_i2i。
        editing_drop_trailing_clean_copy: bool = False,
        # 编辑样本输入退化增广 (见 _parse_editing_degrade_config); None/prob=0 = 关闭
        editing_degrade_config: dict = None,
    ):
        super().__init__()

        self.hf_tokenizer = tokenizer
        self.image_processor = image_processor
        self.seq_length = max_padding_length
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        if gen_max_native_pixels is not None:
            gen_max_native_pixels = int(gen_max_native_pixels)
            if gen_max_native_pixels <= 0:
                raise ValueError(
                    "gen_max_native_pixels must be positive when configured"
                )
        self.gen_max_native_pixels = gen_max_native_pixels
        self.square_crop = square_crop
        # 按任务类型区分的像素范围，未指定时回退到通用值
        self.pixel_config = {
            "generation": {
                "min_pixels": gen_min_pixels if gen_min_pixels is not None else min_pixels,
                "max_pixels": gen_max_pixels if gen_max_pixels is not None else max_pixels,
            },
            "understanding": {
                "min_pixels": und_min_pixels if und_min_pixels is not None else min_pixels,
                "max_pixels": und_max_pixels if und_max_pixels is not None else max_pixels,
            },
            "sft_image_und": {
                "min_pixels": und_min_pixels if und_min_pixels is not None else min_pixels,
                "max_pixels": und_max_pixels if und_max_pixels is not None else max_pixels,
            },
            "editing": {
                "min_pixels": gen_min_pixels if gen_min_pixels is not None else min_pixels,
                "max_pixels": gen_max_pixels if gen_max_pixels is not None else max_pixels,
            },
            "interleaved": {
                "min_pixels": next(
                    v for v in (interleaved_min_pixels, gen_min_pixels, min_pixels) if v is not None
                ),
                "max_pixels": next(
                    v for v in (interleaved_max_pixels, gen_max_pixels, max_pixels) if v is not None
                ),
            },
            "text": {
                "min_pixels": 0,
                "max_pixels": 0,
            },
        }

        self.temporal_patch_size = temporal_patch_size
        self.merge_size = spatial_merge_size
        self.patch_size = patch_size
        self.enable_und_bidirection = enable_und_bidirection
        self.seq_len = max_padding_length

        # 编辑任务参考图编码方式:
        #   "cheers" - 统一编码器 (_encode_editing_cheers)，每张可训练图拆成
        #              noise 块 + clean 块，理解/生成同格式、同压缩率
        self.editing_encode_type = editing_encode_type
        (
            self.image_token_id,
            self.video_token_id,
            self.image_start_id,
            self.image_end_id,
            self.video_start_id,
            self.video_end_id,
            self.time_token_id,
            self.im_start_id,
            self.im_end_id,
            self.nl_ids,
            self.user_ids,
            self.assistant_ids,
            self.pad_id,
        ) = _resolve_hf_mm_token_ids(self.hf_tokenizer)

        # The Qwen chat template emits ``system``/``user``/``assistant`` role
        # headers.  Keep the system ids alongside the existing role ids so the
        # SFT mask can identify the *rendered* segment instead of assuming one
        # ``<|im_end|>`` per input message (tool messages are coalesced by the
        # template).
        self.system_ids = self.hf_tokenizer.encode(
            "system", add_special_tokens=False
        )
        self.tool_ids = self.hf_tokenizer.encode(
            "tool", add_special_tokens=False
        )

        # Packing settings
        self.packing_seq_length = packing_seq_length
        self.is_packing_enabled = packing_seq_length is not None and packing_seq_length > 0

        # CFG (Classifier-Free Guidance) 训练: 以一定概率让生成图片看不到前面的文本
        self.cfg_drop_rate = cfg_drop_rate
        # 编辑任务 CFG 训练: 以一定概率丢弃全部文本，仅保留图像内容（无条件编辑形态）
        self.editing_cfg_drop_rate = editing_cfg_drop_rate
        # 生成任务是否在原始 prompt 前追加随机的指令性前缀。
        self.enable_generation_instruction = enable_generation_instruction

        # T2I → I2I 在线转换: 仅在专用数据流 (data_streams.masked_i2i) 上开启
        if i2i_stream is not None and i2i_stream not in self.I2I_STREAMS:
            raise ValueError(f"Unknown i2i_stream: {i2i_stream!r}")
        self.i2i_stream = i2i_stream
        self.editing_drop_trailing_clean_copy = bool(editing_drop_trailing_clean_copy)
        self.masked_i2i_cfg = self._parse_masked_i2i_config(
            masked_i2i_config, default_cfg_drop_rate=editing_cfg_drop_rate
        )
        self.editing_degrade_cfg = self._parse_editing_degrade_config(editing_degrade_config)

        # 是否开启 think 模式：True 时 reasoning_content → <think>...</think>，False 时丢弃
        self.enable_think = enable_think

        # 模态缓冲区: 按原始 task_type 分组，避免 SFT_IMAGE_UND 与普通
        # UNDERSTANDING 共用元数据不兼容的 batch。
        self._modal_buffers: Dict[TaskType, List[TransfusionTaskSample]] = defaultdict(list)

        # Round-robin batch 调度器
        self._batch_schedule = batch_schedule
        self._batch_schedule_strict = batch_schedule_strict
        self._schedule_weights: Dict[TaskType, float] = {}
        self._schedule_deficit: Dict[TaskType, float] = {}
        self._batch_step_counter = 0
        self._batch_modality_counts: Dict[TaskType, int] = defaultdict(int)
        _MAX_DEFICIT = 10.0
        self._max_deficit = _MAX_DEFICIT

        # 启动预填充：先让各模态 buffer 达到稳定水位，再输出第一个训练 batch。
        # 仅在配置 batch_schedule 时启用，因为此时才能明确目标模态及其比例。
        if buffer_prefill_batches < 0:
            raise ValueError(
                f"buffer_prefill_batches 必须 >= 0，当前为 {buffer_prefill_batches}"
            )
        self._buffer_prefill_batches = int(buffer_prefill_batches)
        self._buffer_prefill_enabled = bool(
            batch_schedule and self._buffer_prefill_batches > 0
        )
        self._buffer_prefill_finished = not self._buffer_prefill_enabled
        self._buffer_prefill_attempts = 0

        if batch_schedule:
            _name_to_type = {
                "text": TaskType.TEXT,
                "understanding": TaskType.UNDERSTANDING,
                "generation": TaskType.GENERATION,
                "editing": TaskType.EDITING,
                "interleaved": TaskType.INTERLEAVED,
            }
            total_weight = sum(batch_schedule.values())
            for name, weight in batch_schedule.items():
                if name not in _name_to_type:
                    logger.warning(
                        f"batch_schedule 中未知模态: {name}, 跳过"
                    )
                    continue
                task_type = _name_to_type[name]
                self._schedule_weights[task_type] = weight / total_weight
                self._schedule_deficit[task_type] = 0.0

        # ==========================================
        # SFT 纯文本 jinja 模板（用于 task_type="sft_text"）
        # ==========================================
        # 仅在显式给出 sft_chat_template_path 时加载；否则 sft_text 使用下方的
        # Qwen3-VL chat template (vl_chat_template)。
        self.sft_chat_template = None
        try:
            if sft_chat_template_path is None:
                raise LookupError
            from jinja2 import Environment

            def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
                return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                                  separators=separators, sort_keys=sort_keys)

            with open(sft_chat_template_path, "r", encoding="utf-8") as f:
                template_str = f.read()
            env = Environment()
            env.filters["tojson"] = _tojson
            self.sft_chat_template = env.from_string(template_str)
            logger.info(f"[SFT] chat template loaded from {sft_chat_template_path}")
        except LookupError:
            pass
        except FileNotFoundError:
            logger.warning(
                f"[SFT] chat template not found at {sft_chat_template_path}; "
                f"task_type=sft_text falls back to the Qwen3-VL chat template."
            )
        except Exception as e:
            logger.warning(f"[SFT] failed to load chat template: {e}")

        # \n token id (单 token)，用于 SFT loss mask 中跳过 role header
        nl_encoded = self.hf_tokenizer.encode("\n", add_special_tokens=False)
        self.nl_single_id = nl_encoded[0] if nl_encoded else None
        # <think> token id：SFT 中 <think> 本身不计 loss（</think> 及思考内容照常计）
        think_encoded = self.hf_tokenizer.encode("<think>", add_special_tokens=False)
        self.think_start_id = think_encoded[0] if len(think_encoded) == 1 else None

        # ==========================================
        # Qwen3-VL chat 模板（用于 task_type="sft_image_und"）
        # ==========================================
        # 默认从 hf_tokenizer 自带的 chat_template 加载（HF Qwen3-VL Processor
        # 会把 chat_template.json 写入 tokenizer），失败回退到查找本地 hf_path/chat_template.json。
        self.vl_chat_template = None
        try:
            from jinja2 import Environment

            def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
                return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                                  separators=separators, sort_keys=sort_keys)

            template_str = None
            if vl_chat_template_path is not None:
                with open(vl_chat_template_path, "r", encoding="utf-8") as f:
                    template_str = f.read()
            else:
                # 1) 优先使用 tokenizer 自带的 chat_template
                tk_tpl = getattr(self.hf_tokenizer, "chat_template", None)
                if isinstance(tk_tpl, str) and "<|vision_start|>" in tk_tpl:
                    template_str = tk_tpl
                else:
                    # 2) 回退：从 tokenizer name_or_path 同目录找 chat_template.json
                    name_or_path = getattr(self.hf_tokenizer, "name_or_path", None)
                    if name_or_path:
                        candidate = os.path.join(name_or_path, "chat_template.json")
                        if os.path.exists(candidate):
                            with open(candidate, "r", encoding="utf-8") as f:
                                template_str = json.load(f).get("chat_template")

            if template_str:
                env = Environment()
                env.filters["tojson"] = _tojson
                self.vl_chat_template = env.from_string(template_str)
                logger.debug("[VL-SFT] Qwen3-VL chat template loaded")
            else:
                logger.warning(
                    "[VL-SFT] Qwen3-VL chat template not found; "
                    "task_type=sft_image_und will be unavailable."
                )
        except Exception as e:
            logger.warning(f"[VL-SFT] failed to load Qwen3-VL chat template: {e}")

    def _build_position_ids(self, input_ids_list, image_thw_grids, shared_blocks=None):
        """
        为任意任务类型构造 3-channel M-RoPE position_ids (3, L).
        对齐 get_rope_index 的语义，但不依赖 vision_start_token_id，纯粹通过
        检测 IMG_PAD (image_token_id) 连续块来定位图像区域。

        规则:
          - 非图像 token (text, BOI, TIME, EOI, EOS 等): 3 通道 = 相同的递增位置
          - 图像 token (IMG_PAD 连续块):
              通道 0 (temporal): offset + t_index
              通道 1 (height):   offset + h_index
              通道 2 (width):    offset + w_index
            其中 offset = 图像块前最后一个 text position + 1
          - 图像块之后的 text 从 offset + max(T, H, W) 继续递增

        Args:
            input_ids_list: token id 列表 (python list of int)
            image_thw_grids: 图像 grid 信息, tensor of shape [num_images, 3] 或 None。
                不含 shared_blocks 中 dst 区间的图像块。
            shared_blocks: [(src_start, dst_start, length)] 或 None。dst 区间整体复用
                src 区间的位置且不占用位置计数 (生成图的 clean 副本复用其 noise 块位置)。
        Returns:
            position_ids: (3, L) long tensor
        """
        L = len(input_ids_list)
        if shared_blocks:
            is_dst = torch.zeros(L, dtype=torch.bool)
            for _, dst, n in shared_blocks:
                is_dst[dst:dst + n] = True
            keep = (~is_dst).nonzero(as_tuple=True)[0]
            position_ids = torch.zeros(3, L, dtype=torch.long)
            position_ids[:, keep] = self._build_position_ids(
                [input_ids_list[i] for i in keep.tolist()], image_thw_grids
            )
            for src, dst, n in shared_blocks:
                position_ids[:, dst:dst + n] = position_ids[:, src:src + n]
            return position_ids

        position_ids = torch.zeros(3, L, dtype=torch.long)

        # 找出所有 IMG_PAD 连续块的 [start, end) 区间
        img_token_id = self.image_token_id
        img_blocks = []
        in_block = False
        for i, tok in enumerate(input_ids_list):
            if tok == img_token_id:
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
            pos = torch.arange(L)
            position_ids[0] = pos
            position_ids[1] = pos
            position_ids[2] = pos
            return position_ids

        num_images = len(img_blocks)
        assert image_thw_grids is not None and len(image_thw_grids) == num_images, (
            f"IMG_PAD 连续块数 {num_images} != image_thw_grids 数 "
            f"{len(image_thw_grids) if image_thw_grids is not None else 0}"
        )

        pos = 0  # 当前 text position counter
        prev_end = 0

        for img_idx, (blk_start, blk_end) in enumerate(img_blocks):
            # 1. 图像块之前的 text tokens (包括 BOI, TIME 等)
            for i in range(prev_end, blk_start):
                position_ids[:, i] = pos
                pos += 1

            # 2. 图像 tokens: 2D 空间位置
            thw = image_thw_grids[img_idx]
            T = thw[0].item() if isinstance(thw[0], torch.Tensor) else int(thw[0])
            H = thw[1].item() if isinstance(thw[1], torch.Tensor) else int(thw[1])
            W = thw[2].item() if isinstance(thw[2], torch.Tensor) else int(thw[2])
            K = T * H * W
            assert blk_end - blk_start == K, f"Image block size {blk_end - blk_start} != T*H*W = {T}*{H}*{W} = {K}"

            offset = pos
            t_index = torch.arange(T).view(-1, 1).expand(-1, H * W).flatten()
            h_index = torch.arange(H).view(1, -1, 1).expand(T, -1, W).flatten()
            w_index = torch.arange(W).view(1, 1, -1).expand(T, H, -1).flatten()

            position_ids[0, blk_start:blk_end] = offset + t_index
            position_ids[1, blk_start:blk_end] = offset + h_index
            position_ids[2, blk_start:blk_end] = offset + w_index

            pos = offset + max(T, H, W)
            prev_end = blk_end

        # 3. 最后一个图像块之后的 text tokens (EOI, EOS 等)
        for i in range(prev_end, L):
            position_ids[:, i] = pos
            pos += 1

        return position_ids

    def _normalize_task_type(self, task_type) -> TaskType:
        """将原始任务类型归一化为用于模态 buffer 的 TaskType。

        TransfusionTaskSample.task_type 在当前数据流中通常是字符串，因此这里同时
        接受字符串和 TaskType，避免 buffer 使用字符串键、scheduler 使用枚举键。
        """
        if isinstance(task_type, str):
            task_type = TaskType.from_str(task_type)
        elif not isinstance(task_type, TaskType):
            task_type = TaskType(int(task_type))

        if task_type == TaskType.MESSAGE or task_type == TaskType.SFT_TEXT:
            return TaskType.TEXT
        if task_type == TaskType.SFT_IMAGE_UND:
            return TaskType.UNDERSTANDING
        return task_type

    def _buffer_task_type(self, task_type) -> TaskType:
        """Return the raw buffer key while preserving text compatibility merges."""
        if isinstance(task_type, str):
            task_type = TaskType.from_str(task_type)
        elif not isinstance(task_type, TaskType):
            task_type = TaskType(int(task_type))
        if task_type in (TaskType.MESSAGE, TaskType.SFT_TEXT):
            return TaskType.TEXT
        return task_type

    @staticmethod
    def _scheduled_task_types(task_type: TaskType) -> tuple[TaskType, ...]:
        """Return raw buffers covered by one configured scheduling modality."""
        if task_type == TaskType.UNDERSTANDING:
            # SFT_IMAGE_UND shares the understanding quota, but must not share
            # its batch because its diffusion metadata is laid out differently.
            return (TaskType.UNDERSTANDING, TaskType.SFT_IMAGE_UND)
        return (task_type,)

    def _buffer_with_capacity(self, task_type: TaskType, batch_size: int):
        """Find one homogeneous raw-task buffer large enough for a batch."""
        for raw_type in self._scheduled_task_types(task_type):
            buffer = self._modal_buffers[raw_type]
            if len(buffer) >= batch_size:
                return raw_type
        return None

    def _get_buffer_prefill_status(self, batch_size: int):
        """计算启动预填充目标及当前进度。

        ``buffer_prefill_batches`` 表示希望预存的总输出 batch 数，并按照
        ``batch_schedule`` 的归一化权重分配给各模态。每个已配置模态至少
        预填充一个完整 batch。

        Returns:
            ready: 所有目标模态是否均已达到预填充水位。
            status: 便于日志记录的各模态进度。
        """
        if not self._buffer_prefill_enabled:
            return True, {}

        ready = True
        status = {}

        for task_type, weight in self._schedule_weights.items():
            required_batches = max(
                1,
                math.ceil(self._buffer_prefill_batches * weight),
            )
            required_samples = required_batches * batch_size
            current_samples = sum(
                len(self._modal_buffers[raw_type])
                for raw_type in self._scheduled_task_types(task_type)
            )

            status[task_type.name] = {
                "current_samples": current_samples,
                "required_samples": required_samples,
                "required_batches": required_batches,
            }
            if current_samples < required_samples:
                ready = False

        return ready, status

    def _select_round_robin(self, batch_size: int) -> "Optional[TaskType]":
        """Deficit-based 确定性调度。

        strict 模式：目标模态 buffer 空时 SkipSample 等待，严格保比例。
        relaxed 模式：目标模态 buffer 空时退而选下一个有数据的模态，
                     饥饿模态 deficit 继续累积，来数据后优先补偿。
        """
        for task_type, weight in self._schedule_weights.items():
            self._schedule_deficit[task_type] += weight

        candidates = sorted(
            self._schedule_deficit.keys(),
            key=lambda t: (-self._schedule_deficit[t], t.value),
        )

        for task_type in candidates:
            if self._schedule_deficit[task_type] > self._max_deficit:
                logger.warning(
                    f"[BatchScheduler] 模态 {task_type.name} deficit "
                    f"超过阈值 {self._max_deficit}，数据供给不足"
                )
                if self._batch_schedule_strict:
                    continue
                else:
                    self._schedule_deficit[task_type] = self._max_deficit
                    continue
            selected_type = self._buffer_with_capacity(task_type, batch_size)
            if selected_type is not None:
                self._schedule_deficit[task_type] -= 1.0
                return selected_type
            if self._batch_schedule_strict:
                # strict: 目标模态没数据，直接等待
                for tt, w in self._schedule_weights.items():
                    self._schedule_deficit[tt] -= w
                return None

        # 所有模态都没数据
        for task_type, weight in self._schedule_weights.items():
            self._schedule_deficit[task_type] -= weight
        return None

    def _select_max_buffer(self, batch_size: int) -> "Optional[TaskType]":
        """原有逻辑：选择 buffer 中样本最多且 >= batch_size 的模态。"""
        selected_task_type = None
        max_count = 0
        for task_type, buffer in self._modal_buffers.items():
            if len(buffer) >= batch_size and len(buffer) > max_count:
                max_count = len(buffer)
                selected_task_type = task_type
        return selected_task_type

    def batch(self, samples: List[TransfusionTaskSample]) -> TransfusionTaskBatch:
        """
        组装最终的 Tensor Batch。
        负责动态 Padding、-100 转换，以及触发 Megatron 原生的 Attention 隔离。

        注意: 同一 batch 中只允许单一原始任务类型的数据。
        MESSAGE 和 TEXT 仍共用一个兼容 buffer；SFT_IMAGE_UND 与普通
        UNDERSTANDING 使用独立 buffer，但共享 understanding 调度配额。
        """
        batch_size = len(samples)

        # 将新样本按原始任务类型分组放入 buffer (MESSAGE 和 TEXT 仍合并)
        for s in samples:
            buffer_type = self._buffer_task_type(s.task_type)
            self._modal_buffers[buffer_type].append(s)

        # 启动阶段先预填充各模态 buffer。预填充完成前通过 SkipSample
        # 阻止 batch 进入训练循环，因此 optimizer 从第一个有效 step 开始
        # 就能看到相对稳定的数据供给。
        if self._buffer_prefill_enabled and not self._buffer_prefill_finished:
            self._buffer_prefill_attempts += 1
            prefill_ready, prefill_status = self._get_buffer_prefill_status(batch_size)

            if not prefill_ready:
                # 首次及每 50 次尝试打印一次进度，避免逐次刷日志。
                if (
                    self._buffer_prefill_attempts == 1
                    or self._buffer_prefill_attempts % 50 == 0
                ):
                    logger.info(
                        "[BatchScheduler] buffer prefill in progress: %s",
                        prefill_status,
                    )
                raise SkipSample()

            self._buffer_prefill_finished = True
            logger.info(
                "[BatchScheduler] buffer prefill completed after %d attempts: %s",
                self._buffer_prefill_attempts,
                prefill_status,
            )

        # 模态选择
        if self._batch_schedule:
            selected_task_type = self._select_round_robin(batch_size)
        else:
            selected_task_type = self._select_max_buffer(batch_size)

        if selected_task_type is None:
            raise SkipSample()

        # 从选中的 buffer 取出 batch_size 个样本
        buffer = self._modal_buffers[selected_task_type]
        samples = buffer[:batch_size]
        self._modal_buffers[selected_task_type] = buffer[batch_size:]

        # 调度统计
        self._batch_step_counter += 1
        self._batch_modality_counts[selected_task_type] += 1
        if self._batch_schedule and self._batch_step_counter % 100 == 0:
            total = self._batch_step_counter
            ratios = {
                k.name: f"{v}/{total}({v / total * 100:.1f}%)"
                for k, v in self._batch_modality_counts.items()
            }
            logger.info(f"[BatchScheduler] step {total}, 模态比例: {ratios}")

        imgs, image_thw_grids = [], []

        # 生成图像掩码和长度
        batch_total_img_und_masks = []
        batch_image_gen_masks = []
        batch_gen_seq_lens = []
        batch_image_und_masks = []
        batch_cheers_noise_flags = []
        # 1. 收集视觉特征和生成掩码
        for s in samples:
            if s.imgs is not None and len(s.imgs) > 0:
                # 兼容 imgs 可能是 list of tensors 或者是被 packing 好的单个大 tensor
                if isinstance(s.imgs, list):
                    imgs.extend(s.imgs)
                else:
                    imgs.append(s.imgs)

            if s.image_thw_grids is not None and len(s.image_thw_grids) > 0:
                image_thw_grids.extend([thw for thw in s.image_thw_grids])

            # 视频逻辑暂时为空
            if s.videos is not None and len(s.videos) > 0:
                raise NotImplementedError

            # 过滤收集一维的生成掩码 (剔除空张量，防止纯理解任务报错)
            if s.total_img_und_mask is not None and len(s.total_img_und_mask) > 0:
                batch_total_img_und_masks.append(s.total_img_und_mask)
            if s.image_generate_mask is not None and len(s.image_generate_mask) > 0:
                batch_image_gen_masks.append(s.image_generate_mask)
            if s.image_gen_seq_lens is not None and len(s.image_gen_seq_lens) > 0:
                batch_gen_seq_lens.extend(s.image_gen_seq_lens)
            if s.image_understand_mask is not None and len(s.image_understand_mask) > 0:
                batch_image_und_masks.append(s.image_understand_mask)
            if s.cheers_noise_flags is not None and len(s.cheers_noise_flags) > 0:
                batch_cheers_noise_flags.extend(s.cheers_noise_flags)

        # 固定 pad 到 seq_length，确保 SP scatter 时 seq_len 能被 TP 整除
        max_seq_len = self.packing_seq_length
        pad_id = self.pad_id
        batch_size = len(samples)

        text_mat = np.full((batch_size, max_seq_len), pad_id, dtype=np.int64)
        target_mat = np.full((batch_size, max_seq_len), pad_id, dtype=np.int64)
        image_input_masks = np.zeros_like(text_mat, dtype=bool)

        for i, s in enumerate(samples):
            seq_len = min(max_seq_len, len(s.text))
            text_mat[i, :seq_len] = s.text.numpy()[:seq_len]
            target_mat[i, :seq_len] = s.target.numpy()[:seq_len]
            image_input_masks[i, :seq_len] = s.image_input_mask.numpy()[:seq_len]

        tokens = torch.from_numpy(text_mat)

        labels = torch.from_numpy(target_mat)
        labels[labels == pad_id] = -100

        # 构造 loss_mask: 对 labels < 0 的位置不计算 loss
        loss_mask = torch.ones(tokens.size(), dtype=torch.float)

        # 构造 FlashMask startend_row_indices [bs, 1, seq, 2] (int32)
        # 从各样本的 cond_startend_row_indices 中取出（已在 encode 阶段构建）
        # 注: CFG drop 已在 encode 阶段处理（移除 text token），此处直接使用 cond_indices
        startend_row_indices = torch.zeros((batch_size, 1, max_seq_len, 2), dtype=torch.int32)

        for b in range(batch_size):
            s = samples[b]
            cond_indices = s.cond_startend_row_indices

            if cond_indices is not None:
                seq_len = min(cond_indices.shape[1], max_seq_len)
                startend_row_indices[b, 0, :seq_len, :] = cond_indices[0, :seq_len, :]

        # attention_mask 由 startend_row_indices 接管
        attention_mask = None

        # position_ids: 从 per-sample 构造的 (3, L) pad 到 (3, B, max_seq_len)
        has_position_ids = any(s.position_ids is not None for s in samples)
        if has_position_ids:
            position_ids = torch.zeros(3, batch_size, max_seq_len, dtype=torch.long)
            for i, s in enumerate(samples):
                if s.position_ids is not None:
                    seq_len = min(max_seq_len, s.position_ids.shape[1])
                    position_ids[:, i, :seq_len] = s.position_ids[:, :seq_len]
        else:
            position_ids = None

        loss_mask[labels < 0] = 0.0

        # 组装 packed_sample_lens: [B, max_num_samples], 用于 sample-level loss averaging
        all_sample_lens = []
        for s in samples:
            if s.packed_sample_lens is not None:
                all_sample_lens.append(s.packed_sample_lens)
            else:
                # 非 packing 场景: 一行就是一个样本
                all_sample_lens.append([len(s.text)])
        max_num_samples = max(len(sl) for sl in all_sample_lens)
        packed_sample_lens_mat = torch.zeros(batch_size, max_num_samples, dtype=torch.long)
        for i, sl in enumerate(all_sample_lens):
            for j, l in enumerate(sl):
                packed_sample_lens_mat[i, j] = l

        # 统计各任务类型的图片数量 (通过 image_start token 计数)
        num_images = 0
        num_gen_images = 0
        num_und_images = 0
        num_edit_images = 0
        # 统计各模态的训练行数
        num_text_rows = 0
        num_und_rows = 0
        num_gen_rows = 0
        num_edit_rows = 0
        for i, s in enumerate(samples):
            # 统计该样本中 image_start token 的数量
            sample_num_images = (s.text == self.image_start_id).sum().item()
            num_images += sample_num_images
            task_type = TaskType.from_str(s.task_type)
            if task_type == TaskType.GENERATION:
                num_gen_images += sample_num_images
                num_gen_rows += 1
            elif task_type == TaskType.UNDERSTANDING or task_type == TaskType.SFT_IMAGE_UND:
                num_und_images += sample_num_images
                num_und_rows += 1
            elif task_type == TaskType.EDITING:
                num_edit_images += len(s.image_gen_seq_lens) if s.image_gen_seq_lens else 0
                num_edit_rows += 1
            elif task_type == TaskType.TEXT or task_type == TaskType.MESSAGE or task_type == TaskType.SFT_TEXT:
                num_text_rows += 1

        return TransfusionTaskBatch(
            __keys__=[s.__key__ for s in samples],
            __subflavors__=[s.__subflavors__ for s in samples],
            pixel_values=torch.vstack(imgs) if len(imgs) > 0 else None,
            pixel_values_videos=None,
            image_grid_thw=torch.from_numpy(np.array(image_thw_grids)) if len(image_thw_grids) > 0 else None,
            video_grid_thw=None,
            image_input_mask=torch.from_numpy(image_input_masks),
            video_input_mask=torch.zeros(image_input_masks.shape, dtype=torch.bool),
            input_ids=tokens,
            attention_mask=attention_mask,
            position_ids=position_ids,
            labels=labels,
            loss_mask=loss_mask,
            total_img_und_mask=torch.cat(batch_total_img_und_masks, dim=0) if batch_total_img_und_masks else None,
            image_generate_mask=torch.cat(batch_image_gen_masks, dim=0) if batch_image_gen_masks else None,
            image_understand_mask=torch.cat(batch_image_und_masks, dim=0) if batch_image_und_masks else None,
            image_gen_seq_lens=torch.tensor(batch_gen_seq_lens, dtype=torch.long) if batch_gen_seq_lens else None,
            max_image_gen_seq_len=max(batch_gen_seq_lens, default=0),
            num_gen_images_per_sample=torch.tensor(
                [len(s.image_gen_seq_lens) if s.image_gen_seq_lens else 0 for s in samples],
                dtype=torch.long,
            ),
            startend_row_indices=startend_row_indices,
            task_type=torch.tensor(
                [self._normalize_task_type(TaskType.from_str(s.task_type)) for s in samples],
                dtype=torch.long,
            ),
            cheers_noise_flags=torch.tensor(batch_cheers_noise_flags, dtype=torch.bool) if batch_cheers_noise_flags else None,
            diff_loss_token_weight=self._concat_diff_loss_token_weights(samples),
            packed_sample_lens=packed_sample_lens_mat,
            num_images=num_images,
            num_gen_images=num_gen_images,
            num_und_images=num_und_images,
            num_edit_images=num_edit_images,
            num_text_rows=num_text_rows,
            num_und_rows=num_und_rows,
            num_gen_rows=num_gen_rows,
            num_edit_rows=num_edit_rows,
        )

    def encode_batch(self, batch: TransfusionTaskBatch) -> dict:
        raw = dataclasses.asdict(batch)
        del raw["__subflavors__"]

        raw["visual_inputs"] = Qwen2_5_VLVisualInputs(
            pixel_values=batch.pixel_values,
            image_grid_thw=batch.image_grid_thw,
        )

        raw["tokens"] = batch.input_ids
        raw["labels"] = batch.labels
        raw["attention_mask"] = batch.attention_mask
        raw["pixel_values"] = batch.pixel_values
        raw["image_grid_thw"] = batch.image_grid_thw
        raw["image_input_mask"] = batch.image_input_mask
        raw["image_generate_mask"] = batch.image_generate_mask
        raw["image_understand_mask"] = batch.image_understand_mask
        raw["image_gen_seq_lens"] = batch.image_gen_seq_lens
        raw["num_gen_images_per_sample"] = batch.num_gen_images_per_sample
        raw["total_img_und_mask"] = batch.total_img_und_mask
        raw["cheers_noise_flags"] = batch.cheers_noise_flags
        raw["diff_loss_token_weight"] = batch.diff_loss_token_weight

        raw["startend_row_indices"] = batch.startend_row_indices
        raw["position_ids"] = batch.position_ids
        raw["packed_sample_lens"] = batch.packed_sample_lens

        return raw

    @stateless(restore_seeds=True)
    def encode_sample(self, sample: RawMultimodalSample) -> TransfusionTaskSample:
        """
        这是主入口，充当路由器 (Dispatcher)
        """

        task_type = TaskType.from_str(sample.task_type)

        if self.i2i_stream and task_type != TaskType.GENERATION:
            raise ValueError(
                f"data_streams.{self.i2i_stream} must point to T2I (task_type=generation) "
                f"data, got task_type={sample.task_type!r} for __key__={sample.__key__}"
            )
        # Filter generation images using their source dimensions before any
        # square crop or Qwen processor resize.  ``gen_max_pixels`` below is a
        # processed-image limit and therefore cannot enforce this policy.
        if task_type == TaskType.GENERATION and self.gen_max_native_pixels is not None:
            if not sample.imgs or any(
                int(image.width) * int(image.height) > self.gen_max_native_pixels
                for image in sample.imgs
            ):
                logger.debug(
                    "Skipping generation sample %s because a source image exceeds "
                    "gen_max_native_pixels=%d",
                    getattr(sample, "__key__", "<unknown>"),
                    self.gen_max_native_pixels,
                )
                raise SkipSample()

        # 纯文本任务跳过 process_vision
        if task_type == TaskType.TEXT or task_type == TaskType.MESSAGE or task_type == TaskType.SFT_TEXT:
            processed_vision = None
        else:
            # 根据任务类型选择对应的像素范围
            px_cfg = self.pixel_config.get(
                sample.task_type,
                {"min_pixels": self.min_pixels, "max_pixels": self.max_pixels},
            )
            if task_type == TaskType.EDITING and self.editing_degrade_cfg["prob"] > 0:
                sample.imgs = self._maybe_degrade_editing_images(sample.imgs, px_cfg)
            processed_vision = process_vision(
                self.image_processor,
                sample.imgs,
                sample.videos,
                min_pixels=px_cfg["min_pixels"],
                max_pixels=px_cfg["max_pixels"],
                square_crop=self.square_crop,
            )

        # 核心分发：根据任务类型，调用专门的私有方法去排布 Token 和 Mask
        if task_type == TaskType.UNDERSTANDING:
            result = self._encode_understanding(sample, processed_vision)
        elif task_type == TaskType.GENERATION and self.i2i_stream == "masked_i2i":
            result = self._encode_masked_i2i(sample, processed_vision)
        elif task_type == TaskType.GENERATION:
            # CFG: 在 encode 阶段根据 cfg_drop_rate 决定是否移除 text token
            cfg_dropped = self.cfg_drop_rate > 0 and random.random() < self.cfg_drop_rate
            result = self._encode_generation(sample, processed_vision, cfg_dropped=cfg_dropped)
        elif task_type == TaskType.EDITING:
            # 编辑 CFG: 以 editing_cfg_drop_rate 概率丢弃全部文本，仅保留图像内容（无条件编辑形态）
            cfg_dropped = self.editing_cfg_drop_rate > 0 and random.random() < self.editing_cfg_drop_rate
            result = self._encode_editing_cheers(sample, processed_vision, cfg_dropped=cfg_dropped)
        elif task_type == TaskType.INTERLEAVED:
            result = self._encode_interleaved(sample, processed_vision)
        elif task_type == TaskType.TEXT:
            result = self._encode_text(sample)
        elif task_type == TaskType.MESSAGE:
            result = self._encode_message(sample)
        elif task_type == TaskType.SFT_TEXT:
            result = self._encode_sft_text(sample)
        elif task_type == TaskType.SFT_IMAGE_UND:
            result = self._encode_sft_image_und(sample, processed_vision)
        else:
            raise ValueError(f"未知的任务类型: {task_type}")

        # 统一处理：将生成器和普通返回值都转为迭代器
        
        if isinstance(result, types.GeneratorType):
            results = result  # 已经是生成器，直接使用
        else:
            results = [result]  # 包装为列表

        for item in results:
            # 检查单条样本是否超过 packing 长度限制，超长则跳过
            if self.is_packing_enabled and item.total_len > self.packing_seq_length:
                logger.warning(
                    f"[SkipSample] Sample exceeds packing_seq_length: "
                    f"total_len={item.total_len}, packing_seq={self.packing_seq_length}, "
                    f"__key__={sample.__key__}, task_type={sample.task_type}"
                )
                raise SkipSample()

            if task_type in (
                TaskType.UNDERSTANDING,
                TaskType.TEXT,
                TaskType.MESSAGE,
                TaskType.SFT_TEXT,
                TaskType.SFT_IMAGE_UND,
                TaskType.INTERLEAVED,
            ) and not (item.target != self.pad_id).any().item():
                logger.warning(
                    f"[SkipSample] No valid CE labels after encoding: "
                    f"__key__={sample.__key__}, task_type={sample.task_type}"
                )
                continue

            # MapDataset 只会在已有 key 前追加自身索引；如果这里不先复制
            # 原始 key，packing buffer 保存出来的状态无法定位回源样本。
            item.__restore_key__ = sample.__restore_key__
            yield item

    def _encode_understanding(self, sample, processed_vision) -> TransfusionTaskSample:
        """
        专门处理【多模态理解/预训练】任务的策略函数。

        数据格式:
        - sample.text: List[str], e.g. ["Hello", "<image>", "world", "<image>", "friend"]
        - sample.mask: List[int], e.g. [1, 0, 1, 0, 1]
        - sample.imgs: List[Image.Image], 按顺序对应 <image> 占位符
        - processed_vision: Qwen2VLImageProcessor 处理后的结果
          - image_inputs: {"pixel_values": tensor, "image_grid_thw": tensor}
          - image_grid_thw: 每张图的 [t, h, w] 网格维度

        对齐 Qwen3-VL chat template:
        <|im_start|>user\n{input with <|vision_start|><|image_pad|>...<|vision_end|>}<|im_end|>\n
        <|im_start|>assistant\n{output}<|im_end|>
        """
        if not isinstance(sample.text, list) or not sample.text:
            raise SkipSample()
        if any(not isinstance(fragment, str) for fragment in sample.text):
            raise SkipSample()
        if sample.mask is None:
            validated_mask = [1] * len(sample.text)
        elif not isinstance(sample.mask, list):
            raise SkipSample()
        else:
            validated_mask = sample.mask
        if len(validated_mask) != len(sample.text):
            raise SkipSample()
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in (0, 1)
            for value in validated_mask
        ):
            raise SkipSample()
        if not any(
            value == 1 and fragment and fragment != "<image>"
            for fragment, value in zip(sample.text, validated_mask)
        ):
            raise SkipSample()

        if sample.imgs is not None and not isinstance(sample.imgs, list):
            raise SkipSample()
        imgs_count = len(sample.imgs) if sample.imgs else 0
        placeholder_count = sum(
            fragment == "<image>" for fragment in sample.text
        )
        if imgs_count != placeholder_count:
            raise SkipSample()
        if not isinstance(processed_vision, dict):
            raise SkipSample()

        # 1. 从 processed_vision 提取视觉特征
        image_inputs = processed_vision.get("image_inputs")
        if image_inputs is None:
            image_inputs = {}
        elif not hasattr(image_inputs, "get"):
            raise SkipSample()
        image_grid_thw = processed_vision.get("image_grid_thw")
        if isinstance(image_grid_thw, torch.Tensor):
            image_grid_thw_ori = image_grid_thw.clone()
            image_grid_thw = image_grid_thw.clone()
        elif isinstance(image_grid_thw, np.ndarray):
            image_grid_thw_ori = image_grid_thw.copy()
            image_grid_thw = image_grid_thw.copy()
        elif image_grid_thw is None:
            image_grid_thw_ori = None
        else:
            raise SkipSample()

        if imgs_count:
            if image_grid_thw_ori is None or not image_inputs:
                raise SkipSample()
            grid_shape = image_grid_thw_ori.shape
            if len(grid_shape) == 1:
                if grid_shape[0] != 3 or imgs_count != 1:
                    raise SkipSample()
                grid_for_validation = image_grid_thw_ori.reshape(1, 3)
            elif len(grid_shape) == 2:
                if grid_shape[1] != 3 or grid_shape[0] != imgs_count:
                    raise SkipSample()
                grid_for_validation = image_grid_thw_ori
            else:
                raise SkipSample()

            if isinstance(grid_for_validation, torch.Tensor):
                if (grid_for_validation <= 0).any().item():
                    raise SkipSample()
                expected_patches = int(
                    grid_for_validation.prod(dim=1).sum().item()
                )
            else:
                if np.any(grid_for_validation <= 0):
                    raise SkipSample()
                expected_patches = int(
                    np.prod(grid_for_validation, axis=1).sum()
                )
            pixel_values_for_validation = image_inputs.get("pixel_values")
            if (
                pixel_values_for_validation is None
                or not hasattr(pixel_values_for_validation, "shape")
                or len(pixel_values_for_validation.shape) == 0
                or pixel_values_for_validation.shape[0] != expected_patches
            ):
                raise SkipSample()
        elif image_grid_thw_ori is not None or image_inputs:
            raise SkipSample()

        if image_grid_thw is not None:
            merge_size = int(self.merge_size)
            if merge_size <= 0:
                raise ValueError(f"Invalid merge_size: {merge_size}")
            if isinstance(image_grid_thw, torch.Tensor):
                if (image_grid_thw[..., 1:] % merge_size != 0).any().item():
                    raise SkipSample()
            elif np.any(image_grid_thw[..., 1:] % merge_size != 0):
                raise SkipSample()
            image_grid_thw[..., 1] = image_grid_thw[..., 1] // merge_size
            image_grid_thw[..., 2] = image_grid_thw[..., 2] // merge_size

        # 提取 pixel_values (Qwen2VLImageProcessor 返回格式)
        if image_inputs:
            pixel_values = image_inputs.get("pixel_values")
        else:
            pixel_values = None

        # 2. 处理文本特征
        text_fragments = list(sample.text)  # 复制一份避免修改原始数据
        mask = list(validated_mask)

        # 2.0 检测文本是否已包含对话模板（如 <|im_start|>system/user/assistant）
        has_template = _has_chat_template(text_fragments)

        # 3. 预处理图片信息：计算每张图的 token 数量
        # image_grid_thw 格式: [num_images, 3] -> [t, h, w] for each image
        # 如果是单张图，可能是 [3] 一维数组
        if image_grid_thw is not None:
            if isinstance(image_grid_thw, np.ndarray):
                if image_grid_thw.ndim == 1:
                    # 单张图: [t, h, w]
                    image_thw_list = [image_grid_thw]
                else:
                    # 多张图: [num_images, 3]
                    image_thw_list = [image_grid_thw[i] for i in range(image_grid_thw.shape[0])]
            elif isinstance(image_grid_thw, torch.Tensor):
                if image_grid_thw.ndim == 1:
                    image_thw_list = [image_grid_thw]
                else:
                    image_thw_list = [image_grid_thw[i] for i in range(image_grid_thw.shape[0])]
            else:
                image_thw_list = [image_grid_thw]
        else:
            image_thw_list = []

        # 计算每张图的 token 数量
        image_patch_counts = []
        for thw in image_thw_list:
            if thw is not None:
                num_patches = int(np.prod(thw)) if isinstance(thw, np.ndarray) else int(thw.prod())
            else:
                num_patches = 256  # 默认值
            image_patch_counts.append(num_patches)

        # 4. 构建 token 序列 - 对齐 Qwen3-VL chat template
        input_ids_list = []
        loss_mask_list = []

        # 基于 mask 判断是否需要训练：mask=0 表示 user（不训练），mask=1 表示 assistant（训练）
        # 当 mask 变化时，需要插入相应的 chat template token
        prev_mask = None
        img_idx = 0

        for i, fragment in enumerate(text_fragments):
            current_mask = mask[i] if i < len(mask) else 1

            # 检测 mask 变化，插入角色切换 token（仅在数据没有自带模板时）
            if not has_template:
                if prev_mask is None:
                    # 第一个 fragment，根据 mask 决定开头
                    if current_mask == 0:
                        # user 开头: <|im_start|>user\n
                        role_prefix = [self.im_start_id] + self.user_ids + self.nl_ids
                    else:
                        # assistant 开头: <|im_start|>assistant\n
                        role_prefix = [self.im_start_id] + self.assistant_ids + self.nl_ids
                    input_ids_list.extend(role_prefix)
                    loss_mask_list.extend([0] * len(role_prefix))
                elif prev_mask != current_mask:
                    # mask 发生变化，需要切换角色
                    if current_mask == 1:
                        # user(0) → assistant(1): <|im_end|>\n<|im_start|>assistant\n
                        role_switch = ([self.im_end_id] + self.nl_ids
                                       + [self.im_start_id] + self.assistant_ids + self.nl_ids)
                    else:
                        # assistant(1) → user(0): <|im_end|>\n<|im_start|>user\n
                        role_switch = ([self.im_end_id] + self.nl_ids
                                       + [self.im_start_id] + self.user_ids + self.nl_ids)
                    input_ids_list.extend(role_switch)
                    loss_mask_list.extend([0] * len(role_switch))

            if fragment == "<image>":
                # 插入图片 token 序列
                # cheers: <|vision_start|> + <time_token> + N*<|image_pad|> + <|vision_end|>
                if img_idx < imgs_count:
                    num_patches = image_patch_counts[img_idx] if img_idx < len(image_patch_counts) else 256

                    # 超长跳过机制：检查加入该 image token 后是否会在截断位置
                    # 如果 input_ids[packing_seq_length - 1] 会落在 image_token 上，则不加入该 image
                    current_len = len(input_ids_list)
                    extra_tokens = 3  # start+time+patches+end
                    image_token_len = num_patches + extra_tokens
                    new_len = current_len + image_token_len
                    if new_len > self.packing_seq_length:
                        # cheers: start+time 占 2 位，image_pad 从 +2 开始
                        pad_offset = 2
                        image_token_start = current_len + pad_offset
                        image_token_end = image_token_start + num_patches
                        truncate_idx = self.packing_seq_length - 1
                        if image_token_start <= truncate_idx < image_token_end:
                            logger.debug(
                                f"[Understanding] Skip image token due to truncation at image_token, "
                                f"current_len={current_len}, image_token_len={image_token_len}, "
                                f"packing_seq={self.packing_seq_length}, __key__={sample.__key__}"
                            )
                            break

                    input_ids_list.extend(
                        [self.image_start_id]
                        + [self.time_token_id]
                        + [self.image_token_id] * num_patches
                        + [self.image_end_id]
                    )

                    # 图片不参与 loss 计算
                    loss_mask_list.extend([0] * (num_patches + extra_tokens))

                    img_idx += 1
                else:
                    # 图片数量不足，跳过
                    input_ids_list.append(self.image_token_id)
                    loss_mask_list.append(0)
            elif fragment:
                # 处理普通文本，根据 mask 决定是否参与训练
                text_tokens = self.hf_tokenizer.encode(fragment, add_special_tokens=False)

                # 检查是否超长，如果超长则截断
                current_len = len(input_ids_list)
                remaining_len = self.packing_seq_length - current_len
                if remaining_len <= 0:
                    break
                if len(text_tokens) > remaining_len:
                    text_tokens = text_tokens[:remaining_len]

                input_ids_list.extend(text_tokens)
                # mask=0 表示 user（不训练），mask=1 表示 assistant（训练）
                loss_mask_list.extend([current_mask] * len(text_tokens))
            else:
                # 空 fragment 不更新 prev_mask，避免触发无意义的角色切换
                continue

            prev_mask = current_mask

        # 4.2 添加结尾: <|im_end|>（仅在数据没有自带模板时，且还有空间）
        if not has_template and len(input_ids_list) < self.packing_seq_length:
            input_ids_list.append(self.im_end_id)
            # 如果最后是 assistant，结束标记参与训练；如果是 user，不参与
            loss_mask_list.append(1 if prev_mask == 1 else 0)

        # 5. 转换为 numpy/torch
        input_ids = np.array(input_ids_list, dtype=np.int64)
        # image_input_mask 直接由 input_ids 计算得到
        image_input_mask = torch.from_numpy(input_ids == self.image_token_id)
        loss_mask = torch.tensor(loss_mask_list, dtype=torch.float)

        # 6. 构建 Labels (用于训练): 下一个 token 预测
        pad_id = self.pad_id
        loss_mask_np = loss_mask.numpy()
        self._exclude_think_start_from_loss(input_ids, loss_mask_np)
        target = _build_next_token_targets(input_ids, loss_mask_np, pad_id)

        # 7. 理解任务 mask 构建
        num_image_tokens = np.sum(input_ids == self.image_token_id)
        # cheers: 理解图也过 diffusion head（加噪去噪），mask 在 raw ViT token 维度
        image_generate_mask = np.ones(num_image_tokens, dtype=bool)
        image_understand_mask = np.ones(num_image_tokens, dtype=bool)
        total_img_und_mask = np.ones(num_image_tokens, dtype=bool)
        # 每张图的 raw ViT token 数 (用于 sigmas/noise 展开)
        if isinstance(image_grid_thw_ori, np.ndarray):
            if image_grid_thw_ori.ndim == 1:
                image_gen_seq_lens = [int(np.prod(image_grid_thw_ori))]
            else:
                image_gen_seq_lens = [
                    int(np.prod(image_grid_thw_ori[i]))
                    for i in range(min(img_idx, image_grid_thw_ori.shape[0]))
                ]
        elif isinstance(image_grid_thw_ori, torch.Tensor):
            if image_grid_thw_ori.ndim == 1:
                image_gen_seq_lens = [int(image_grid_thw_ori.prod().item())]
            else:
                image_gen_seq_lens = [
                    int(image_grid_thw_ori[i].prod().item())
                    for i in range(min(img_idx, image_grid_thw_ori.shape[0]))
                ]
        else:
            image_gen_seq_lens = [int(np.prod(thw)) for thw in image_thw_list]

        # 7.1 构建 3D M-RoPE position_ids（理解任务）
        # Cheers 的视觉块为 <vision_start> <time> IMG_PAD... <vision_end>。
        # 直接按连续 IMG_PAD 块定位图像，避免 <time> 使 get_rope_index 无法识别视觉块。
        merged_grids = image_grid_thw[:img_idx] if image_grid_thw is not None else None
        position_ids = self._build_position_ids(input_ids.tolist(), merged_grids)

        # 8. 转换 image_thw_grids 为 List[torch.Tensor]
        # 只使用实际添加的图片 (img_idx 个)，跳过因超长未添加的图片
        image_thw_final = []
        if image_grid_thw_ori is not None:
            if isinstance(image_grid_thw_ori, np.ndarray):
                if image_grid_thw_ori.ndim == 1:
                    image_thw_final = [torch.from_numpy(image_grid_thw_ori)] if img_idx > 0 else []
                else:
                    image_thw_final = [
                        torch.from_numpy(image_grid_thw_ori[i]) 
                        for i in range(min(img_idx, image_grid_thw_ori.shape[0]))
                    ]
            elif isinstance(image_grid_thw_ori, torch.Tensor):
                if image_grid_thw_ori.ndim == 1:
                    image_thw_final = [image_grid_thw_ori] if img_idx > 0 else []
                else:
                    image_thw_final = [
                        image_grid_thw_ori[i] for i in range(min(img_idx, image_grid_thw_ori.shape[0]))
                        ]

        # 8.1 截取 pixel_values，只保留实际使用的图片 patches
        # pixel_values 格式: [total_patches, channels] 或 [total_patches, ...]
        # 注意: pixel_values 行数对应 merge 前的 patch 数 (t*h*w)，
        #       必须使用 image_grid_thw_ori (未除以 merge_size) 来计算截断位置，
        #       而不是 image_patch_counts（基于除以 merge_size 后的 grid 计算的）。
        if pixel_values is not None and img_idx < imgs_count:
            # 基于原始 grid (merge 前) 计算实际使用的 patches 总数
            if image_grid_thw_ori is not None:
                if isinstance(image_grid_thw_ori, np.ndarray):
                    if image_grid_thw_ori.ndim == 1:
                        used_patches = int(np.prod(image_grid_thw_ori)) if img_idx > 0 else 0
                    else:
                        used_patches = sum(
                            int(np.prod(image_grid_thw_ori[i]))
                            for i in range(min(img_idx, image_grid_thw_ori.shape[0]))
                        )
                elif isinstance(image_grid_thw_ori, torch.Tensor):
                    if image_grid_thw_ori.ndim == 1:
                        used_patches = int(image_grid_thw_ori.prod().item()) if img_idx > 0 else 0
                    else:
                        used_patches = sum(
                            int(image_grid_thw_ori[i].prod().item())
                            for i in range(min(img_idx, image_grid_thw_ori.shape[0]))
                        )
                else:
                    used_patches = sum(image_patch_counts[:img_idx])
            else:
                used_patches = 0
            if hasattr(pixel_values, 'shape') and len(pixel_values.shape) > 0:
                pixel_values = pixel_values[:used_patches]

        # 9. 构建 FlashMask startend_row_indices
        # cheers: 理解图也走 diffusion，需要双向 attention
        cond_indices = create_sample_startend_row_indices(
            input_ids=torch.from_numpy(input_ids),
            img_start_id=self.image_start_id,
            img_end_id=self.image_end_id,
            bidirectional=True,
        )

        # ===== DEBUG: 采样一条理解样本落盘，采集后关闭 =====
        debug_dir = os.environ.get("TRANSFUSION_DEBUG_DIR", "")
        _debug_limit = int(os.environ.get("TRANSFUSION_DEBUG_NUM", "1024"))
        if debug_dir:
            if not hasattr(self, "_debug_und_seen"):
                self._debug_und_seen = set()
                self._debug_und_total = 0
            if self._debug_und_total < _debug_limit:
                self._debug_und_total += 1
                _source = "understanding"
                if _source not in self._debug_und_seen:
                    self._debug_und_seen.add(_source)
                    # 跨进程去重：原子创建标记文件，成功则写，失败则跳过
                    os.makedirs(debug_dir, exist_ok=True)
                    safe_source = str(_source).replace("/", "_")[:60]
                    marker = os.path.join(debug_dir, f".seen_{safe_source}")
                    try:
                        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                        os.close(fd)
                    except FileExistsError:
                        pass
                    else:
                        sample_key = getattr(sample, "__key__", "unknown")

                        decoded_text = self.hf_tokenizer.decode(input_ids.tolist(), skip_special_tokens=False)
                        image_pad_token = self.hf_tokenizer.decode([self.image_token_id])
                        for cnt in image_patch_counts[:img_idx]:
                            decoded_text = decoded_text.replace(image_pad_token * cnt, f"{image_pad_token}*{cnt}", 1)

                        train_tokens = self.hf_tokenizer.decode(
                            [tid for tid, m in zip(input_ids.tolist(), loss_mask_list) if m == 1],
                            skip_special_tokens=False
                        )

                        debug_info = (
                            f"{'='*80}\n"
                            f"[source={_source}] key={sample_key}\n"
                            f"[完整输入序列] (len={len(input_ids)}):\n{decoded_text}\n"
                            f"{'-'*40}\n"
                            f"[训练部分]:\n{train_tokens}\n"
                            f"{'-'*40}\n"
                            f"[图片] 原始={imgs_count}, 实际使用={img_idx}, grid_thw={image_thw_list[:img_idx]}\n"
                            f"{'='*80}\n\n"
                        )

                        debug_file = os.path.join(debug_dir, "debug_understanding.txt")
                        with open(debug_file, "a", encoding="utf-8") as f:
                            f.write(debug_info)

                        if sample.imgs:
                            for i, img in enumerate(sample.imgs[:img_idx]):
                                if img is None:
                                    continue
                                if isinstance(img, str):
                                    with open(debug_file, "a", encoding="utf-8") as f:
                                        f.write(f"  img[{i}] path: {img}\n")
                                else:
                                    img_path = os.path.join(debug_dir, f"{safe_source}_img{i}.png")
                                    try:
                                        img.save(img_path)
                                    except Exception:
                                        pass
        # ===== END DEBUG =====

        return TransfusionTaskSample(
            __key__=sample.__key__,
            __subflavors__=sample.__subflavors__,
            imgs=pixel_values if pixel_values is not None else [],
            image_thw_grids=image_thw_final,
            image_input_mask=image_input_mask,
            total_img_und_mask=torch.from_numpy(total_img_und_mask),
            image_generate_mask=torch.from_numpy(image_generate_mask),
            image_understand_mask=torch.from_numpy(image_understand_mask),
            image_gen_seq_lens=image_gen_seq_lens,
            videos=[],
            video_input_mask=torch.zeros_like(image_input_mask)
            if len(image_input_mask) > 0
            else torch.empty(0, dtype=torch.bool),
            task_type=sample.task_type,
            text=torch.from_numpy(input_ids),
            target=torch.from_numpy(target),
            total_len=len(input_ids),
            position_ids=position_ids,
            cond_startend_row_indices=cond_indices,
        )

    # 生成任务的指令性 prompt 模板
    GEN_INSTRUCTION_PROMPTS = [
        # 中文指令
        "请根据以下描述生成一张图片：",
        "根据下面的描述生成图片：",
        "生成图片：",
        "请画一张图：",
        "帮我生成一张图片：",
        "根据描述创建图像：",
        "请根据文字描述绘制图片：",
        "按照以下内容生成图片：",
        "生成一张符合描述的图片：",
        "请为以下内容创作一张图片：",
        "根据提示生成图像：",
        "图片生成：",
        # 英文指令
        "Generate an image based on the following description: ",
        "Create an image: ",
        "Please generate an image: ",
        "Draw an image based on: ",
        "Create a picture: ",
        "Generate: ",
        "Please draw: ",
        "Create an image from the description: ",
        "Generate a picture: ",
        "Please create an image based on: ",
    ]

    def _encode_generation(self, sample, processed_vision, cfg_dropped: bool = False) -> TransfusionTaskSample:
        """
        专门处理【文生图/多模态生成】任务的策略函数 (ViT 编码)。

        对齐 Qwen3-VL chat template:
        <|im_start|>user\n{instruction}{prompt}<|im_end|>\n
        <|im_start|>assistant\n<|vision_start|><|image_pad|>...<|vision_end|><|im_end|>

        Args:
            cfg_dropped: 是否为 CFG drop 模式。若为 True，移除全部文本和
                chat wrapper，只保留视觉生成块。
        """
        # ====== ViT 模式 ======
        image_thw_grids_ori = processed_vision["image_grid_thw"].clone()
        image_thw_grids = processed_vision["image_grid_thw"]
        # cheers: LLM sequence 用 merged grid，但保留 ori 用于 noise 展开
        image_thw_grids[..., 1] = image_thw_grids[..., 1] // 2
        image_thw_grids[..., 2] = image_thw_grids[..., 2] // 2
        flattened_imgs = processed_vision.get("image_inputs")
        num_image_patches = image_thw_grids.prod()

        # 2. 处理文本特征。默认追加随机指令性 prompt；关闭开关时只保留原始 prompt。
        if self.enable_generation_instruction:
            instruction = random.choice(self.GEN_INSTRUCTION_PROMPTS)
            instruction_tokens = self.hf_tokenizer.encode(
                instruction, add_special_tokens=False
            )
        else:
            instruction_tokens = []
        text_tokens = self.hf_tokenizer.encode(sample.text[0], add_special_tokens=False)
        output_struct = getattr(sample, "output_struct", None)
        struct_tokens = (
            self.hf_tokenizer.encode(
                f"<think>\n{output_struct}\n</think>\n",
                add_special_tokens=False,
            )
            if output_struct else []
        )

        # text_tokens = self.hf_tokenizer.encode(
        #     sample.text[0],
        #     add_special_tokens=False,
        #     max_length=512,
        #     truncation=True
        #     )

        # 3. 拼接 Qwen3-VL chat template:
        # <|im_start|>user\n{instruction}{text}<|im_end|>\n
        # <|im_start|>assistant\n<|vision_start|><time_token><|image_pad|>...<|vision_end|><|im_end|>
        if cfg_dropped:
            # CFG drop: visual-only unconditional branch, without chat tokens.
            input_ids_list = (
                [self.image_start_id]  # <|vision_start|>
                + [self.time_token_id]  # <time_token>
                + [self.image_token_id] * num_image_patches  # <|image_pad|>...
                + [self.image_end_id]  # <|vision_end|>
            )
        else:
            input_ids_list = (
                [self.im_start_id] + self.user_ids + self.nl_ids  # <|im_start|>user\n
                + instruction_tokens  # {instruction}
                + text_tokens  # {prompt}
                + [self.im_end_id] + self.nl_ids  # <|im_end|>\n
                + [self.im_start_id] + self.assistant_ids + self.nl_ids  # <|im_start|>assistant\n
                + struct_tokens  # optional structured description of target image
                + [self.image_start_id]  # <|vision_start|>
                + [self.time_token_id]  # <time_token>
                + [self.image_token_id] * num_image_patches  # <|image_pad|>...
                + [self.image_end_id]  # <|vision_end|>
                + [self.im_end_id]  # <|im_end|>
                # [self.pad_id] +
                # text_tokens  # {prompt}
                # + [self.image_start_id]  # <|vision_start|>
                # + [self.time_token_id]  # <time_token>
                # + [self.image_token_id] * num_image_patches  # <|image_pad|>...
                # + [self.image_end_id]  # <|vision_end|>
            )

        # A vision block must be kept as a whole.  Truncating only the text
        # side leaves pixel_values/grid_thw describing more embeddings than
        # image_pad tokens in the model sequence, which is later misdetected as
        # a video stream.  Generation samples cannot be split into text-only
        # chunks, so reject them before returning the encoded sample.
        if (
            self.is_packing_enabled
            and len(input_ids_list) > self.packing_seq_length
        ):
            logger.debug(
                "[Generation] skip sample exceeding packing_seq_length: "
                "total_len=%d, packing_seq=%d, __key__=%s",
                len(input_ids_list),
                self.packing_seq_length,
                sample.__key__,
            )
            raise SkipSample()
        input_ids = np.array(input_ids_list, dtype=np.int64)

        # 4. 构建 Labels
        pad_id = self.pad_id
        target = np.full_like(input_ids, pad_id)
        # labels 左移一位
        target = np.roll(target, shift=-1)
        target[-1] = pad_id

        # 5. 构建掩码
        image_input_mask = torch.from_numpy(input_ids == self.image_token_id)
        total_img_und_mask = torch.zeros(num_image_patches, dtype=torch.bool)
        # cheers: image_gen_seq_lens 用原始 raw token 数
        image_gen_seq_lens = [int(image_thw_grids_ori.prod().item())]

        image_generate_mask = torch.ones(num_image_patches, dtype=torch.bool)
        # cheers: understand_mask 与 generate_mask 同维度 (raw ViT tokens)
        image_understand_mask = torch.zeros(num_image_patches, dtype=torch.bool)

        # 6. 构建 3D M-RoPE position_ids
        position_ids = self._build_position_ids(input_ids_list, image_thw_grids)

        # 7. 构建 FlashMask startend_row_indices (生成任务: bidirectional=True)
        cond_indices = create_sample_startend_row_indices(
            input_ids=torch.from_numpy(input_ids),
            img_start_id=self.image_start_id,
            img_end_id=self.image_end_id,
            bidirectional=True,  # 生成任务使用双向 attention
        )

        # ==========================================
        # 8. 返回标准出口对象
        # ==========================================
        return TransfusionTaskSample(
            __key__=sample.__key__,
            __subflavors__=sample.__subflavors__,
            imgs=flattened_imgs["pixel_values"] if flattened_imgs else [],
            # cheers 模式: 传原始 grid (ViT 需要 raw resolution)
            image_thw_grids=image_thw_grids_ori,
            image_input_mask=image_input_mask,
            total_img_und_mask=total_img_und_mask,
            image_generate_mask=image_generate_mask,
            image_understand_mask=image_understand_mask,
            image_gen_seq_lens=image_gen_seq_lens,
            videos=[],
            video_input_mask=torch.zeros_like(image_input_mask),
            task_type=sample.task_type,
            text=torch.from_numpy(input_ids),
            target=torch.from_numpy(target),
            total_len=len(input_ids),
            position_ids=position_ids,
            cond_startend_row_indices=cond_indices,
        )

    def _encode_editing_cheers(self, sample, processed_vision, cfg_dropped: bool = False) -> TransfusionTaskSample:
        """
        【Cheers 统一编码器】图像编辑 / 图文交错专用编码函数。

        Cheers 特点:
          - 统一编码器: 理解图与生成图走同一条 ViT 路径, 相同 32x 压缩率 (Qwen-VL, merge=2)。
          - 统一格式: 每个图像块都是 <|vision_start|><time><|image_pad|>*N_merged<|vision_end|>。
          - 加噪在像素级、ViT 之前完成 (由 step/model 依据 sigmas 施加)。

        逐图布局 (按 sample.mask 决定):
          - 参考图 (mask=0):  单个 clean 块 (time=0), 放在 user 轮。
          - 生成图 (mask=1):  noise 块 + clean 块相邻拼接, 放在 assistant 轮:
              <noise_vis_start><time><pad>*N<noise_vis_end><clean_vis_start><time><pad>*N<clean_vis_end>
            editing_drop_trailing_clean_copy=True 时, 样本末尾的生成图 (其后无文本/图像)
            只保留 noise 块: 该 clean 块没有后文消费, 去掉不改变 noise 块的计算与 loss。
            clean 块整块 (含 vision_start/time/vision_end) 复用 noise 块的 M-RoPE 位置,
            且不占用位置计数: 后文位置与"该图只出现一次"一致。

        Attention (见 _build_cheers_editing_startend_row_indices):
          - 文本因果; 图像块内部双向; 图像整体因果(只看前文)。
          - clean 块后文可见; noise 块后文(含相邻 clean 块)不可见。

        像素复制: 生成图的 raw patch 复制两份 (noise copy + clean copy) 均过 ViT;
        clean/参考 copy 的 sigma=0 (不加噪), noise copy 的 sigma=t。

        掩码约定 (cheers 分支, 均基于 merged token):
          - total_img_und_mask:    逐 image_pad token(序列顺序), clean/ref=True, noise=False。
          - image_understand_mask: 逐 merged vision token(pixel copy 顺序), clean/ref=True。
          - image_generate_mask:   逐 merged vision token(pixel copy 顺序), noise=True。
          - image_gen_seq_lens / cheers_noise_flags: 逐 copy(raw 计数), noise copy 随机 sigma。
        """
        # 1. 提取 ViT 处理结果 (raw grid + raw pixel patches)
        image_thw_grids_raw = processed_vision["image_grid_thw"]  # [num_img, 3] raw
        flattened_imgs = processed_vision.get("image_inputs")
        pixel_values = flattened_imgs["pixel_values"] if flattened_imgs else None

        mask = sample.mask
        num_imgs = image_thw_grids_raw.shape[0] if image_thw_grids_raw is not None else 0

        # 2. 每张原图的 raw / merged token 计数 + raw patch 偏移
        if num_imgs > 0:
            raw_counts = image_thw_grids_raw.prod(dim=1).tolist()
            merged_grids = image_thw_grids_raw.clone()
            merged_grids[..., 1] = merged_grids[..., 1] // 2
            merged_grids[..., 2] = merged_grids[..., 2] // 2
            merged_counts = merged_grids.prod(dim=1).tolist()
        else:
            raw_counts, merged_counts = [], []
            merged_grids = torch.empty((0, 3), dtype=torch.long)
        raw_offsets = [0]
        for c in raw_counts:
            raw_offsets.append(raw_offsets[-1] + int(c))

        # 3. 文本编码
        text_tokens = []
        for text in sample.text:
            if text == "<image>":
                text_tokens.append([])
            else:
                text_tokens.append(self.hf_tokenizer.encode(text, add_special_tokens=False))

        # 4. 遍历 sample.text 构建 token 序列
        input_ids_list = []
        input_struct = getattr(sample, "input_struct", None)
        output_struct = getattr(sample, "output_struct", None)
        editing_instruction = "\n".join(
            fragment.strip()
            for fragment in sample.text
            if isinstance(fragment, str)
            and fragment.strip()
            and fragment != "<image>"
        )
        output_struct_tokens = (
            self.hf_tokenizer.encode(
                f"<think>\n{input_struct or ''}\n"
                f"{editing_instruction}\n{output_struct}\n</think>\n",
                add_special_tokens=False,
            )
            if output_struct else []
        )
        total_img_und_mask = []      # 逐 image_pad token (序列顺序)
        image_generate_mask = []     # 逐 merged vision token (pixel copy 顺序)
        image_understand_mask = []   # 逐 merged vision token (pixel copy 顺序)
        image_gen_seq_lens = []      # 逐 copy raw 计数 (pixel 顺序)
        cheers_noise_flags = []      # 逐 copy
        pixel_slices = []            # 逐 copy raw patch 切片
        copy_thw_raw_list = []       # 逐 copy raw thw (送 ViT)
        position_thw_list = []       # 逐块 merged thw (序列顺序, 不含复用位置的 clean 副本)
        noise_block_ranges = []      # noise 块 (vis_start_pos, vis_end_pos)
        shared_pos_blocks = []       # (noise_start, clean_start, len): clean 副本复用 noise 块位置
        def emit_block(img_i, is_noise, pos_src=None):
            mc = int(merged_counts[img_i])
            rc = int(raw_counts[img_i])
            vis_start_pos = len(input_ids_list)
            input_ids_list.append(self.image_start_id)
            input_ids_list.append(self.time_token_id)
            input_ids_list.extend([self.image_token_id] * mc)
            input_ids_list.append(self.image_end_id)
            vis_end_pos = len(input_ids_list) - 1
            total_img_und_mask.append(torch.full((mc,), not is_noise, dtype=torch.bool))
            image_generate_mask.append(torch.full((mc,), is_noise, dtype=torch.bool))
            image_understand_mask.append(torch.full((mc,), not is_noise, dtype=torch.bool))
            if pixel_values is not None:
                off = raw_offsets[img_i]
                pixel_slices.append(pixel_values[off:off + rc])
            copy_thw_raw_list.append([int(x) for x in image_thw_grids_raw[img_i]])
            image_gen_seq_lens.append(rc)
            cheers_noise_flags.append(bool(is_noise))
            if pos_src is None:
                position_thw_list.append([int(x) for x in merged_grids[img_i]])
            else:
                shared_pos_blocks.append((pos_src, vis_start_pos, vis_end_pos - vis_start_pos + 1))
            if is_noise:
                noise_block_ranges.append((vis_start_pos, vis_end_pos))
            return vis_start_pos

        buffer_ops = []  # ("text", tokens) | ("clean", img_i)

        def flush_user():
            if not buffer_ops:
                return
            if not cfg_dropped:
                input_ids_list.extend(
                    [self.im_start_id] + self.user_ids + self.nl_ids
                )
            for op in buffer_ops:
                if op[0] == "text":
                    if not cfg_dropped:
                        input_ids_list.extend(op[1])
                else:
                    emit_block(op[1], is_noise=False)
            if not cfg_dropped:
                input_ids_list.extend([self.im_end_id] + self.nl_ids)
            buffer_ops.clear()

        img_idx = 0
        for idx, text in enumerate(sample.text):
            is_image = (text == "<image>")
            is_gen = is_image and int(mask[idx]) == 1
            if is_gen:
                flush_user()
                if not cfg_dropped:
                    input_ids_list.extend(
                        [self.im_start_id] + self.assistant_ids + self.nl_ids
                    )
                    input_ids_list.extend(output_struct_tokens)
                noise_start = emit_block(img_idx, is_noise=True)
                is_trailing = not any(
                    later == "<image>" or (isinstance(later, str) and later.strip())
                    for later in sample.text[idx + 1:]
                )
                if not (self.editing_drop_trailing_clean_copy and is_trailing):
                    emit_block(img_idx, is_noise=False, pos_src=noise_start)
                if not cfg_dropped:
                    input_ids_list.extend([self.im_end_id] + self.nl_ids)
                img_idx += 1
            elif is_image:
                buffer_ops.append(("clean", img_idx))
                img_idx += 1
            else:
                buffer_ops.append(("text", text_tokens[idx]))
        flush_user()
        # 移除末尾多余的 \n
        if not cfg_dropped and input_ids_list and \
                input_ids_list[-len(self.nl_ids):] == self.nl_ids:
            input_ids_list = input_ids_list[:-len(self.nl_ids)]

        # As with text-to-image generation, never let batch padding truncate a
        # partial image block while the full duplicated editing image is still
        # sent through the vision tower.
        if (
            self.is_packing_enabled
            and len(input_ids_list) > self.packing_seq_length
        ):
            logger.debug(
                "[Editing] skip sample exceeding packing_seq_length: "
                "total_len=%d, packing_seq=%d, __key__=%s",
                len(input_ids_list),
                self.packing_seq_length,
                sample.__key__,
            )
            raise SkipSample()

        input_ids = np.array(input_ids_list, dtype=np.int64)

        # 5. Labels: 编辑任务无文本 LM loss, 全部 pad
        pad_id = self.pad_id
        target = np.full_like(input_ids, pad_id)
        target = np.roll(target, shift=-1)
        target[-1] = pad_id

        # 6. 合并掩码
        image_input_mask = torch.from_numpy(input_ids == self.image_token_id)
        total_img_und_mask = torch.cat(total_img_und_mask).bool() if total_img_und_mask \
            else torch.empty(0, dtype=torch.bool)
        image_generate_mask = torch.cat(image_generate_mask).bool() if image_generate_mask \
            else torch.empty(0, dtype=torch.bool)
        image_understand_mask = torch.cat(image_understand_mask).bool() if image_understand_mask \
            else torch.empty(0, dtype=torch.bool)

        # 7. 复制后的 pixel_values 与 raw thw (逐 copy)
        new_pixel_values = torch.cat(pixel_slices, dim=0) if pixel_slices else []
        image_thw_grids = copy_thw_raw_list  # list[[t,h,w]] raw, 逐 copy

        # 8. position_ids (merged thw, 逐块; 生成图 clean 副本复用 noise 块位置)
        editing_thw_grids = torch.tensor(position_thw_list, dtype=torch.long) \
            if position_thw_list else None
        position_ids = self._build_position_ids(
            input_ids_list, editing_thw_grids, shared_blocks=shared_pos_blocks
        )

        # 9. FlashMask
        cond_indices = self._build_cheers_editing_startend_row_indices(
            input_ids=torch.from_numpy(input_ids),
            noise_block_ranges=noise_block_ranges,
        )

        # 10. 返回
        return TransfusionTaskSample(
            __key__=sample.__key__,
            __subflavors__=sample.__subflavors__,
            imgs=new_pixel_values,
            image_thw_grids=image_thw_grids,
            image_input_mask=image_input_mask,
            total_img_und_mask=total_img_und_mask,
            image_generate_mask=image_generate_mask,
            image_understand_mask=image_understand_mask,
            image_gen_seq_lens=image_gen_seq_lens,
            videos=[],
            video_input_mask=torch.zeros_like(image_input_mask),
            task_type=sample.task_type,
            text=torch.from_numpy(input_ids),
            target=torch.from_numpy(target),
            total_len=len(input_ids),
            position_ids=position_ids,
            cheers_noise_flags=cheers_noise_flags if cheers_noise_flags else None,
            cond_startend_row_indices=cond_indices,
        )

    def _encode_interleaved(self, sample, processed_vision) -> TransfusionTaskSample:
        """图文交错生成 (task_type="interleaved")：assistant 输出文本和图像交替出现。

        sample.text / sample.mask 一一对应，mask=0 为 user 片段，mask=1 为 assistant
        片段；"<image>" 按顺序对应 sample.imgs。相邻同角色片段合并为一个轮次:
          <|im_start|>user\\n{参考图 clean 块}{文本}<|im_end|>\\n
          <|im_start|>assistant\\n{文本}{生成图 noise 块}{生成图 clean 块}{文本}...<|im_end|>

        Loss:
          - assistant 文本和 assistant 的 <|im_end|> 计 CE (<think> 本身除外)。
          - 生成图 noise 块的 <|vision_start|> 计 CE，模型学会何时开始出图；块内其余
            token 不计 CE，图像本身走 diffusion loss。
          - 生成图后接 clean 块，后文只能看到 clean 块 (noise 块对后文不可见)。
            clean 块复用 noise 块的 M-RoPE 位置。
            editing_drop_trailing_clean_copy=True 时样本末尾生成图省掉 clean 块。
        超过 packing_seq_length 的样本整条丢弃。
        """
        image_thw_grids_raw = processed_vision["image_grid_thw"]
        flattened_imgs = processed_vision.get("image_inputs")
        pixel_values = flattened_imgs["pixel_values"] if flattened_imgs else None

        raw_counts = image_thw_grids_raw.prod(dim=1).tolist()
        merged_grids = image_thw_grids_raw.clone()
        merged_grids[..., 1] = merged_grids[..., 1] // self.merge_size
        merged_grids[..., 2] = merged_grids[..., 2] // self.merge_size
        merged_counts = merged_grids.prod(dim=1).tolist()
        raw_offsets = [0]
        for count in raw_counts:
            raw_offsets.append(raw_offsets[-1] + int(count))

        input_ids_list = []
        loss_mask_list = []
        total_img_und_mask = []      # 逐 image_pad token (序列顺序)
        image_generate_mask = []     # 逐 merged vision token (pixel copy 顺序)
        image_understand_mask = []
        image_gen_seq_lens = []      # 逐 copy raw 计数
        cheers_noise_flags = []      # 逐 copy
        pixel_slices = []
        copy_thw_raw_list = []
        position_thw_list = []       # 逐块 merged thw (序列顺序, 不含复用位置的 clean 副本)
        noise_block_ranges = []
        shared_pos_blocks = []       # (noise_start, clean_start, len): clean 副本复用 noise 块位置

        def emit_block(img_i, is_noise, pos_src=None):
            mc = int(merged_counts[img_i])
            rc = int(raw_counts[img_i])
            vis_start_pos = len(input_ids_list)
            input_ids_list.extend(
                [self.image_start_id, self.time_token_id]
                + [self.image_token_id] * mc
                + [self.image_end_id]
            )
            # noise 块的 <|vision_start|> 是"开始出图"的决策 token，计 CE
            loss_mask_list.extend([1 if is_noise else 0] + [0] * (mc + 2))
            vis_end_pos = len(input_ids_list) - 1
            total_img_und_mask.append(torch.full((mc,), not is_noise, dtype=torch.bool))
            image_generate_mask.append(torch.full((mc,), is_noise, dtype=torch.bool))
            image_understand_mask.append(torch.full((mc,), not is_noise, dtype=torch.bool))
            if pixel_values is not None:
                off = raw_offsets[img_i]
                pixel_slices.append(pixel_values[off:off + rc])
            copy_thw_raw_list.append([int(x) for x in image_thw_grids_raw[img_i]])
            image_gen_seq_lens.append(rc)
            cheers_noise_flags.append(bool(is_noise))
            if pos_src is None:
                position_thw_list.append([int(x) for x in merged_grids[img_i]])
            else:
                shared_pos_blocks.append((pos_src, vis_start_pos, vis_end_pos - vis_start_pos + 1))
            if is_noise:
                noise_block_ranges.append((vis_start_pos, vis_end_pos))
            return vis_start_pos

        def close_turn(is_assistant):
            input_ids_list.append(self.im_end_id)
            loss_mask_list.append(1 if is_assistant else 0)

        fragments = [
            (frag, int(m))
            for frag, m in zip(sample.text, sample.mask)
            if frag == "<image>" or (isinstance(frag, str) and frag)
        ]
        prev_role = None
        img_idx = 0
        for frag_idx, (frag, role) in enumerate(fragments):
            if role != prev_role:
                if prev_role is not None:
                    close_turn(prev_role == 1)
                    input_ids_list.extend(self.nl_ids)
                    loss_mask_list.extend([0] * len(self.nl_ids))
                role_ids = self.assistant_ids if role == 1 else self.user_ids
                header = [self.im_start_id] + role_ids + self.nl_ids
                input_ids_list.extend(header)
                loss_mask_list.extend([0] * len(header))
                prev_role = role
            if frag == "<image>":
                if role == 1:
                    noise_start = emit_block(img_idx, is_noise=True)
                    is_trailing = frag_idx == len(fragments) - 1
                    if not (self.editing_drop_trailing_clean_copy and is_trailing):
                        emit_block(img_idx, is_noise=False, pos_src=noise_start)
                else:
                    emit_block(img_idx, is_noise=False)
                img_idx += 1
            else:
                tokens = self.hf_tokenizer.encode(frag, add_special_tokens=False)
                input_ids_list.extend(tokens)
                loss_mask_list.extend([role] * len(tokens))
        if prev_role is not None:
            close_turn(prev_role == 1)

        if len(input_ids_list) > self.packing_seq_length:
            logger.debug(
                "[Interleaved] skip sample exceeding packing_seq_length: "
                "total_len=%d, packing_seq=%d, __key__=%s",
                len(input_ids_list),
                self.packing_seq_length,
                sample.__key__,
            )
            raise SkipSample()

        input_ids = np.array(input_ids_list, dtype=np.int64)
        loss_mask = np.array(loss_mask_list, dtype=np.float32)
        self._exclude_think_start_from_loss(input_ids, loss_mask)
        target = _build_next_token_targets(input_ids, loss_mask, self.pad_id)

        image_input_mask = torch.from_numpy(input_ids == self.image_token_id)
        position_ids = self._build_position_ids(
            input_ids_list, torch.tensor(position_thw_list, dtype=torch.long),
            shared_blocks=shared_pos_blocks,
        )
        cond_indices = self._build_cheers_editing_startend_row_indices(
            input_ids=torch.from_numpy(input_ids),
            noise_block_ranges=noise_block_ranges,
        )

        return TransfusionTaskSample(
            __key__=sample.__key__,
            __subflavors__=sample.__subflavors__,
            imgs=torch.cat(pixel_slices, dim=0) if pixel_slices else [],
            image_thw_grids=copy_thw_raw_list,
            image_input_mask=image_input_mask,
            total_img_und_mask=torch.cat(total_img_und_mask).bool(),
            image_generate_mask=torch.cat(image_generate_mask).bool(),
            image_understand_mask=torch.cat(image_understand_mask).bool(),
            image_gen_seq_lens=image_gen_seq_lens,
            videos=[],
            video_input_mask=torch.zeros_like(image_input_mask),
            task_type=sample.task_type,
            text=torch.from_numpy(input_ids),
            target=torch.from_numpy(target),
            total_len=len(input_ids),
            position_ids=position_ids,
            cheers_noise_flags=cheers_noise_flags,
            cond_startend_row_indices=cond_indices,
        )

    # ==========================================
    # Masked I2I (T2I 样本在线构造)
    # ==========================================
    I2I_STREAMS = ("masked_i2i",)

    MASKED_I2I_INSTRUCTION_PROMPTS = [
        "补全图片中被遮挡的区域，使整张图符合描述：",
        "根据描述补全这张图片：",
        "请根据以下描述完成这张图片：",
        "Complete the masked regions of the image to match the description: ",
        "Fill in the missing parts of the image based on: ",
        "Complete this image according to the description: ",
    ]

    # 编辑退化增广: 以 prob 概率对一条编辑样本的所有图 (参考图 + 目标图) 施加同一种、
    # 同一参数的退化, 让模型学会“模糊/低清/磨皮的输入也要原样保持”。只退化参考图会教成
    # “顺便修图”, 所以必须两边一起退化。退化在最终训练分辨率上做 (先按 smart_resize 缩放)。
    _EDITING_DEGRADE_DEFAULTS = {
        "prob": 0.0,
        "ops": {"blur": 0.4, "lowres": 0.3, "smooth": 0.3},   # 退化类型及采样权重
        "blur_sigma": [0.8, 2.5],      # blur 的 sigma 范围 (训练分辨率下的像素)
        "lowres_factor": [2.0, 4.0],   # lowres 的缩小倍数范围
        "smooth_sigma": [1.5, 3.0],    # smooth 的模糊 sigma 范围
        "smooth_edge": 24.0,           # smooth: 梯度幅值 >= 该值的边缘完全保留
    }

    @classmethod
    def _parse_editing_degrade_config(cls, config) -> dict:
        cfg = dict(cls._EDITING_DEGRADE_DEFAULTS)
        unknown = set(config or {}) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown editing_degrade config keys: {sorted(unknown)}")
        cfg.update(config or {})
        prob = float(cfg["prob"])
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"editing_degrade.prob must be in [0, 1], got {prob}")
        ops = {str(k): float(v) for k, v in dict(cfg["ops"]).items() if float(v) > 0}
        bad_ops = set(ops) - {"blur", "lowres", "smooth"}
        if bad_ops or (prob > 0 and not ops):
            raise ValueError(
                "editing_degrade.ops must contain positive weights for "
                f"blur/lowres/smooth, got {cfg['ops']}"
            )

        def _range(name, lower):
            lo, hi = (float(v) for v in cfg[name])
            if not lower <= lo <= hi:
                raise ValueError(f"editing_degrade.{name} requires {lower} <= lo <= hi, got {cfg[name]}")
            return [lo, hi]

        if float(cfg["smooth_edge"]) <= 0:
            raise ValueError("editing_degrade.smooth_edge must be > 0")
        cfg.update(
            prob=prob,
            ops=ops,
            blur_sigma=_range("blur_sigma", 0.0),
            lowres_factor=_range("lowres_factor", 1.0),
            smooth_sigma=_range("smooth_sigma", 0.0),
            smooth_edge=float(cfg["smooth_edge"]),
        )
        return cfg

    def _maybe_degrade_editing_images(self, images, px_cfg):
        """按 editing_degrade.prob 对编辑样本的全部图施加同一退化; 未命中时原样返回。"""
        cfg = self.editing_degrade_cfg
        if not images or random.random() >= cfg["prob"]:
            return images
        if not all(isinstance(img, Image.Image) for img in images):
            return images
        if any(min(img.size) <= 4 for img in images):
            return images  # 交给 process_vision 统一 SkipSample
        names = list(cfg["ops"])
        op = random.choices(names, weights=[cfg["ops"][n] for n in names])[0]
        key = {"blur": "blur_sigma", "lowres": "lowres_factor", "smooth": "smooth_sigma"}[op]
        param = random.uniform(*cfg[key])

        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        factor = int(self.image_processor.patch_size) * int(self.image_processor.merge_size)
        out = []
        for img in images:
            if self.square_crop:
                img = _center_crop_square(img)
            img = img.convert("RGB")
            try:
                h, w = smart_resize(img.height, img.width, factor=factor,
                                    min_pixels=px_cfg["min_pixels"], max_pixels=px_cfg["max_pixels"])
            except ValueError:
                return images  # 极端长宽比等, 交给 process_vision 原逻辑处理
            if (w, h) != img.size:
                img = img.resize((w, h), Image.Resampling.BICUBIC)
            out.append(_degrade_image(img, op, param, cfg["smooth_edge"]))
        return out

    _MASKED_I2I_DEFAULTS = {
        "mask_ratio_min": 0.3,
        "mask_ratio_max": 1.0,
        # 每个样本按权重随机选一种 mask 形态:
        #   random   - 随机格子 (random_cell x random_cell 个 32px merged token 为一格)
        #   box      - 单个随机矩形被遮挡 (inpainting)
        #   outpaint - 只保留一个随机矩形, 其余遮挡 (outpainting)
        "mask_types": {"random": 0.3, "box": 0.4, "outpaint": 0.3},
        "random_cell": 2,
        # 可见 (未遮挡) 区域 diffusion loss 的相对权重; 0 = 只在 mask 区域算 loss
        "visible_loss_weight": 0.0,
        # 丢弃全部文本的概率 (保留 masked 参考图); None = 沿用 editing_cfg_drop_rate
        "cfg_drop_rate": None,
        # 由 pretrain 入口读取 (masked_i2i_diff loss 权重), encoder 不使用
        "diff_loss_weight": None,
    }

    @classmethod
    def _parse_masked_i2i_config(cls, config, default_cfg_drop_rate: float) -> dict:
        cfg = dict(cls._MASKED_I2I_DEFAULTS)
        unknown = set(config or {}) - set(cfg)
        if unknown:
            raise ValueError(f"Unknown masked_i2i config keys: {sorted(unknown)}")
        cfg.update(config or {})
        lo, hi = float(cfg["mask_ratio_min"]), float(cfg["mask_ratio_max"])
        if not 0.0 < lo <= hi <= 1.0:
            raise ValueError(
                f"masked_i2i requires 0 < mask_ratio_min <= mask_ratio_max <= 1, got {lo}, {hi}"
            )
        mask_types = {str(k): float(v) for k, v in dict(cfg["mask_types"]).items() if float(v) > 0}
        bad_types = set(mask_types) - {"random", "box", "outpaint"}
        if bad_types or not mask_types:
            raise ValueError(
                "masked_i2i.mask_types must contain positive weights for "
                f"random/box/outpaint, got {cfg['mask_types']}"
            )
        if int(cfg["random_cell"]) < 1:
            raise ValueError("masked_i2i.random_cell must be >= 1")
        if float(cfg["visible_loss_weight"]) < 0:
            raise ValueError("masked_i2i.visible_loss_weight must be >= 0")
        if cfg["cfg_drop_rate"] is None:
            cfg["cfg_drop_rate"] = default_cfg_drop_rate
        cfg.update(
            mask_ratio_min=lo,
            mask_ratio_max=hi,
            mask_types=mask_types,
            random_cell=int(cfg["random_cell"]),
            visible_loss_weight=float(cfg["visible_loss_weight"]),
            cfg_drop_rate=float(cfg["cfg_drop_rate"]),
        )
        return cfg

    @staticmethod
    def _random_rect(mh: int, mw: int, area: float):
        """随机长宽比 (1/3~3) 的矩形, 面积约为 area 个 token, 返回 (top, left, h, w)。"""
        aspect = math.exp(random.uniform(math.log(1 / 3), math.log(3)))
        h = min(mh, max(1, round(math.sqrt(area * aspect))))
        w = min(mw, max(1, math.ceil(area / h)))
        h = min(mh, max(h, math.ceil(area / w)))
        top = random.randint(0, mh - h)
        left = random.randint(0, mw - w)
        return top, left, h, w

    def _sample_masked_i2i_mask(self, mh: int, mw: int) -> torch.Tensor:
        """在 merged token 网格 (每格 32px) 上采样 mask, True = 遮挡。"""
        cfg = self.masked_i2i_cfg
        n = mh * mw
        ratio = random.uniform(cfg["mask_ratio_min"], cfg["mask_ratio_max"])
        mask = torch.zeros(mh, mw, dtype=torch.bool)
        if ratio >= 1.0:
            mask[:] = True
            return mask

        names = list(cfg["mask_types"])
        mask_type = random.choices(names, weights=[cfg["mask_types"][k] for k in names])[0]
        if mask_type == "random":
            c = cfg["random_cell"]
            gh, gw = math.ceil(mh / c), math.ceil(mw / c)
            k = max(1, round(ratio * gh * gw))
            cells = torch.zeros(gh * gw, dtype=torch.bool)
            cells[random.sample(range(gh * gw), k)] = True
            mask = (
                cells.view(gh, gw)
                .repeat_interleave(c, dim=0)
                .repeat_interleave(c, dim=1)[:mh, :mw]
                .contiguous()
            )
        elif mask_type == "box":
            top, left, h, w = self._random_rect(mh, mw, ratio * n)
            mask[top:top + h, left:left + w] = True
        else:  # outpaint
            keep_area = (1.0 - ratio) * n
            if keep_area >= 1:
                mask[:] = True
                top, left, h, w = self._random_rect(mh, mw, keep_area)
                mask[top:top + h, left:left + w] = False
            else:
                mask[:] = True

        if not mask.any():
            mask.view(-1)[random.randrange(n)] = True
        return mask

    def _single_image_layout(self, processed_vision):
        """校验单张生成图的 ViT 输入, 返回 (grid, pixel_values, t, mh, mw, patch)。"""
        grid = processed_vision["image_grid_thw"]
        image_inputs = processed_vision.get("image_inputs") or {}
        pixel_values = image_inputs.get("pixel_values")
        if grid is None or pixel_values is None or grid.shape[0] != 1:
            raise SkipSample()
        t, h, w = (int(x) for x in grid[0])
        num_raw, dim = pixel_values.shape
        patch = math.isqrt(dim // (3 * self.temporal_patch_size))
        if 3 * self.temporal_patch_size * patch * patch != dim or num_raw != t * h * w:
            raise ValueError(
                f"Unexpected pixel_values layout {tuple(pixel_values.shape)} for grid {(t, h, w)}"
            )
        return grid, pixel_values, t, h // self.merge_size, w // self.merge_size, patch

    def _merged_to_raw(self, merged: torch.Tensor, t: int) -> torch.Tensor:
        """merged token 网格上的逐 token 量 → raw patch 行 (行序 t, mh, mw, merge, merge)。"""
        return merged.flatten().repeat(t).repeat_interleave(self.merge_size ** 2)

    def _encode_ref_target_i2i(
        self, sample, grid, ref_pixel_values, pixel_values, *,
        task_type: str, instruction_prompts, cfg_drop_rate: float,
        noise_copy_weight: torch.Tensor,
    ) -> TransfusionTaskSample:
        """
        构造 "参考图 (被破坏的目标图) + 指令/prompt → 目标图" 的编辑样本。
        序列布局复用 _encode_editing_cheers:
          user: <ref clean block>{instruction}{prompt}
          assistant: <target noise block><target clean block>
        noise_copy_weight 为目标图 noise copy 上逐 raw token 的 diff loss 权重, 按
        pixel_values 的 merge-block 行序给出; 这里转成 raster 行序, 与 step 中的
        image_pred / image_target 对齐。
        """
        t, h, w = (int(x) for x in grid[0])
        ms = self.merge_size
        noise_copy_weight = (
            noise_copy_weight.view(t, h // ms, w // ms, ms, ms)
            .permute(0, 1, 3, 2, 4)
            .reshape(-1)
        )
        editing_vision = {
            "image_grid_thw": torch.cat([grid, grid], dim=0),
            "image_inputs": {"pixel_values": torch.cat([ref_pixel_values, pixel_values], dim=0)},
        }
        instruction = (
            random.choice(instruction_prompts) if self.enable_generation_instruction else ""
        )
        editing_sample = types.SimpleNamespace(
            __key__=sample.__key__,
            __subflavors__=sample.__subflavors__,
            task_type=task_type,
            text=["<image>", instruction + sample.text[0], "<image>"],
            mask=[0, 0, 1],
            input_struct=None,
            output_struct=None,
        )
        cfg_dropped = cfg_drop_rate > 0 and random.random() < cfg_drop_rate
        result = self._encode_editing_cheers(editing_sample, editing_vision, cfg_dropped=cfg_dropped)
        result.diff_loss_token_weight = torch.cat([
            noise_copy_weight if is_noise else torch.ones(seq_len, dtype=torch.float32)
            for is_noise, seq_len in zip(result.cheers_noise_flags, result.image_gen_seq_lens)
        ])
        return result

    def _encode_masked_i2i(self, sample, processed_vision) -> TransfusionTaskSample:
        """
        T2I 样本 → masked I2I 编辑样本。

        参考图 = 目标图在 merged token (32px) 粒度上随机 mask, mask 区域填
        N(0,1) 像素噪声 (与 flow matching 的 x_1 同分布, 同一 patch 的 temporal
        复制共享噪声, 与 step 中的噪声构造一致); 目标图 = 原图。
        diff loss 只作用于 mask 区域 (可见区域权重 = visible_loss_weight)。
        """
        cfg = self.masked_i2i_cfg
        grid, pixel_values, t, mh, mw, patch = self._single_image_layout(processed_vision)
        num_raw, dim = pixel_values.shape
        tps = self.temporal_patch_size

        raw_mask = self._merged_to_raw(self._sample_masked_i2i_mask(mh, mw), t)
        generator = torch.Generator().manual_seed(random.getrandbits(63))
        num_masked = int(raw_mask.sum())
        noise = torch.randn(num_masked, 3, 1, patch, patch, generator=generator)
        noise = noise.expand(-1, -1, tps, -1, -1).reshape(num_masked, dim)
        masked_pixel_values = pixel_values.clone()
        masked_pixel_values[raw_mask] = noise.to(pixel_values.dtype)

        noise_copy_weight = torch.full((num_raw,), cfg["visible_loss_weight"], dtype=torch.float32)
        noise_copy_weight[raw_mask] = 1.0
        return self._encode_ref_target_i2i(
            sample, grid, masked_pixel_values, pixel_values,
            task_type="masked_i2i",
            instruction_prompts=self.MASKED_I2I_INSTRUCTION_PROMPTS,
            cfg_drop_rate=cfg["cfg_drop_rate"],
            noise_copy_weight=noise_copy_weight,
        )

    def _build_cheers_editing_startend_row_indices(self, input_ids, noise_block_ranges):
        """
        Cheers 编辑 FlashMask。初始化对齐 create_sample_startend_row_indices:
          LTS = max(L-1,0) (下三角全可见), UTE = col_idx (标准 causal)。

        规则:
          - 每个 <vis_start>..<vis_end> 块内部 bidirectional (UTE=first_patch)。
          - noise 块的 key 对所有后文(含相邻 clean 块)不可见:
              LTS[noise 块位置] = vis_end+1 → query q>vis_end 无法看到这些 key。
          - clean/ref 块与文本沿用默认因果, 后文可正常看到 clean 块。
        """
        L = len(input_ids)
        device = input_ids.device
        col_idx = torch.arange(L, device=device, dtype=torch.int32)
        cond_LTS = torch.full((L,), max(L - 1, 0), device=device, dtype=torch.int32)
        cond_UTE = col_idx.clone()

        starts = (input_ids == self.image_start_id).nonzero(as_tuple=True)[0]
        ends = (input_ids == self.image_end_id).nonzero(as_tuple=True)[0]
        min_len = min(len(starts), len(ends))
        for k in range(min_len):
            s, e = starts[k].item(), ends[k].item()
            if s + 1 < L and input_ids[s + 1].item() == self.time_token_id:
                first_patch = s + 2
            else:
                first_patch = s + 1
            patch_cols_mask = (col_idx >= first_patch) & (col_idx < e)
            if patch_cols_mask.any():
                cond_UTE[patch_cols_mask] = first_patch

        for vis_start, vis_end in noise_block_ranges:
            block_mask = (col_idx >= vis_start) & (col_idx <= vis_end)
            if block_mask.any():
                new_lts = min(vis_end + 1, max(L - 1, 0))
                cur = cond_LTS[block_mask]
                cond_LTS[block_mask] = torch.minimum(
                    cur, torch.full_like(cur, new_lts)
                )

        cond_startend_row_indices = torch.stack([cond_LTS, cond_UTE], dim=-1).unsqueeze(0)
        return cond_startend_row_indices

    def _exclude_think_start_from_loss(
        self, input_ids: np.ndarray, loss_mask: np.ndarray
    ) -> None:
        """<think> 本身不计 loss；思考内容和 </think> 仍按原 mask 计。原地修改 loss_mask。"""
        think_start_id = getattr(self, "think_start_id", None)
        if think_start_id is not None:
            loss_mask[input_ids == think_start_id] = 0

    def _encode_text(self, sample):
        """
        专门处理【纯文本预训练】任务的策略函数 (生成器版本)。
        纯文本预训练数据不需要加 template，直接编码原始文本。

        数据格式 (来自 TextCooker 流式读取):
        - sample.text: List[str], 文本片段列表 (通常是单个文本)
        - sample.mask: List[int], 与 text 对应的训练掩码 (1=训练, 0=跳过)
        - sample.imgs: None
        - sample.videos: None

        按 packing_seq_length 切分长文本，每次 yield 一个 TransfusionTaskSample。
        """
        # 1. 处理文本片段 - 流式处理，逐片段编码
        text_fragments = sample.text
        mask = sample.mask if sample.mask else [1] * len(text_fragments)

        # 2. 构建 token 序列 - 纯文本预训练不加 template，直接编码
        input_ids_list = []
        loss_mask_list = []

        for i, fragment in enumerate(text_fragments):
            fragment_mask = mask[i] if i < len(mask) else 1

            if fragment and isinstance(fragment, str) and fragment.strip():
                # 编码文本片段
                for j in range(0, len(fragment), self.hf_tokenizer.max_len_single_sentence):
                    chunk = fragment[j : min(j + self.hf_tokenizer.max_len_single_sentence, len(fragment))]
                    text_tokens = self.hf_tokenizer.encode(chunk, add_special_tokens=False)

                    # 添加文本内容，根据 mask 决定是否参与训练
                    input_ids_list.extend(text_tokens)
                    loss_mask_list.extend([fragment_mask] * len(text_tokens))

        # 3. 添加 <|im_end|> 作为结束标记
        input_ids_list.append(self.im_end_id)
        loss_mask_list.append(1)  # 结束标记参与训练

        # 4. 转换为 numpy/torch
        input_ids = np.array(input_ids_list, dtype=np.int64)
        loss_mask = np.array(loss_mask_list, dtype=np.float32)
        self._exclude_think_start_from_loss(input_ids, loss_mask)

        total_len = len(input_ids)
        if total_len == 0:
            return  # 空文本，不产出任何样本

        # 5. 按 packing_seq_length 切分，流式 yield
        max_seq_len = self.packing_seq_length
        pad_id = self.pad_id
        chunk_idx = 0

        for start in range(0, total_len, max_seq_len):
            end = min(start + max_seq_len, total_len)
            chunk_input_ids = input_ids[start:end]
            chunk_loss_mask = loss_mask[start:end]

            # 构建 Labels (用于训练): 下一个 token 预测
            chunk_target = _build_next_token_targets(
                chunk_input_ids, chunk_loss_mask, pad_id
            )

            chunk_len = len(chunk_input_ids)
            seq_len = chunk_len

            # 6. 纯文本任务：没有图片和视频
            image_input_mask = torch.zeros(seq_len, dtype=torch.bool)

            # 7. 构建 3D M-RoPE position_ids (纯文本：3个通道值相同)
            position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(3, -1).clone()

            # 8. 构建 FlashMask startend_row_indices (纯文本: 标准 causal attention)
            cond_indices = create_sample_startend_row_indices(
                input_ids=torch.from_numpy(chunk_input_ids),
                img_start_id=self.image_start_id,
                img_end_id=self.image_end_id,
                bidirectional=False,  # 纯文本使用标准 causal attention
            )

            yield TransfusionTaskSample(
                __key__=f"{sample.__key__}_chunk{chunk_idx}",
                __subflavors__=sample.__subflavors__,
                imgs=[],
                image_thw_grids=[],
                image_input_mask=image_input_mask,
                total_img_und_mask=torch.empty(0, dtype=torch.bool),
                image_generate_mask=torch.empty(0, dtype=torch.bool),
                image_understand_mask=torch.empty(0, dtype=torch.bool),
                image_gen_seq_lens=[],
                videos=[],
                video_input_mask=torch.zeros(seq_len, dtype=torch.bool),
                task_type=sample.task_type,
                text=torch.from_numpy(chunk_input_ids),
                target=torch.from_numpy(chunk_target),
                total_len=chunk_len,  # 实际有效长度（不含 padding）
                position_ids=position_ids,
                cond_startend_row_indices=cond_indices,
            )
            chunk_idx += 1

    def _encode_message(self, sample):
        """
        专门处理【message 文本预训练】任务的策略函数。

        数据格式 (来自 MessageCooker):
        - sample.text: List[str], 文本片段列表
        - sample.mask: List[int], 对应每个片段的 mask，0 表示 user（不训练），1 表示 assistant（训练）
        - sample.imgs: None
        - sample.videos: None

        与 _encode_text 类似，按 packing_seq_length 切分长文本，每次 yield 一个 TransfusionTaskSample。

        对齐 Qwen3-VL chat template:
        <|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>
        """
        # 1. 处理文本片段
        text_fragments = list(sample.text)
        mask = list(sample.mask) if sample.mask else [0] * len(text_fragments)

        # 2. 构建 token 序列 - 对齐 Qwen3-VL chat template
        input_ids_list = []
        loss_mask_list = []

        # 基于 mask 判断是否需要训练：mask=0 表示 user（不训练），mask=1 表示 assistant（训练）
        # 当 mask 变化时，需要插入相应的 chat template token
        prev_mask = None

        for i, fragment in enumerate(text_fragments):
            current_mask = mask[i] if i < len(mask) else 1

            # 检测 mask 变化，插入角色切换 token
            if prev_mask is None:
                # 第一个 fragment，根据 mask 决定开头
                if current_mask == 0:
                    # user 开头: <|im_start|>user\n
                    role_prefix = [self.im_start_id] + self.user_ids + self.nl_ids
                else:
                    # assistant 开头: <|im_start|>assistant\n
                    role_prefix = [self.im_start_id] + self.assistant_ids + self.nl_ids
                input_ids_list.extend(role_prefix)
                loss_mask_list.extend([0] * len(role_prefix))
            elif prev_mask != current_mask:
                # mask 发生变化，需要切换角色
                if current_mask == 1:
                    # user(0) → assistant(1): <|im_end|>\n<|im_start|>assistant\n
                    role_switch = [self.im_end_id] + self.nl_ids +\
                          [self.im_start_id] + self.assistant_ids + self.nl_ids
                else:
                    # assistant(1) → user(0): <|im_end|>\n<|im_start|>user\n
                    role_switch = [self.im_end_id] + self.nl_ids +\
                          [self.im_start_id] + self.user_ids + self.nl_ids
                input_ids_list.extend(role_switch)
                loss_mask_list.extend([0] * len(role_switch))

            if fragment and isinstance(fragment, str):
                # 处理普通文本，根据 mask 决定是否参与训练
                text_tokens = self.hf_tokenizer.encode(fragment, add_special_tokens=False)
                input_ids_list.extend(text_tokens)
                # mask=0 表示 user（不训练），mask=1 表示 assistant（训练）
                loss_mask_list.extend([current_mask] * len(text_tokens))

            prev_mask = current_mask

        # 添加结尾: <|im_end|>
        input_ids_list.append(self.im_end_id)
        # 如果最后是 assistant，结束标记参与训练；如果是 user，不参与
        loss_mask_list.append(1 if prev_mask == 1 else 0)

        # 4. 转换为 numpy/torch
        input_ids = np.array(input_ids_list, dtype=np.int64)
        loss_mask = np.array(loss_mask_list, dtype=np.float32)
        self._exclude_think_start_from_loss(input_ids, loss_mask)

        total_len = len(input_ids)
        if total_len == 0:
            return  # 空文本，不产出任何样本

        # 5. 按 packing_seq_length 切分，流式 yield
        max_seq_len = self.packing_seq_length
        pad_id = self.pad_id
        chunk_idx = 0

        for start in range(0, total_len, max_seq_len):
            end = min(start + max_seq_len, total_len)
            chunk_input_ids = input_ids[start:end]
            chunk_loss_mask = loss_mask[start:end]

            # 构建 Labels (用于训练): 下一个 token 预测
            chunk_target = _build_next_token_targets(
                chunk_input_ids, chunk_loss_mask, pad_id
            )

            chunk_len = len(chunk_input_ids)
            seq_len = chunk_len

            # 6. 纯文本任务：没有图片和视频
            image_input_mask = torch.zeros(seq_len, dtype=torch.bool)

            # 7. 构建 3D M-RoPE position_ids (纯文本：3个通道值相同)
            position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(3, -1).clone()

            # 8. 构建 FlashMask startend_row_indices (message: 标准 causal attention)
            cond_indices = create_sample_startend_row_indices(
                input_ids=torch.from_numpy(chunk_input_ids),
                img_start_id=self.image_start_id,
                img_end_id=self.image_end_id,
                bidirectional=False,  # message 使用标准 causal attention
            )

            yield TransfusionTaskSample(
                __key__=f"{sample.__key__}_chunk{chunk_idx}",
                __subflavors__=sample.__subflavors__,
                imgs=[],
                image_thw_grids=[],
                image_input_mask=image_input_mask,
                total_img_und_mask=torch.empty(0, dtype=torch.bool),
                image_generate_mask=torch.empty(0, dtype=torch.bool),
                image_understand_mask=torch.empty(0, dtype=torch.bool),
                image_gen_seq_lens=[],
                videos=[],
                video_input_mask=torch.zeros(seq_len, dtype=torch.bool),
                task_type=sample.task_type,
                text=torch.from_numpy(chunk_input_ids),
                target=torch.from_numpy(chunk_target),
                total_len=chunk_len,  # 实际有效长度（不含 padding）
                position_ids=position_ids,
                cond_startend_row_indices=cond_indices,
            )
            chunk_idx += 1

    def _compute_sft_loss_mask(
        self,
        input_ids: list,
        all_messages: list,
        prompt_messages: list,
        labels: list,
    ) -> list:
        """Build the SFT mask from the segments actually rendered by the template.

        A direct ``segment_index == message_index`` mapping is incorrect for
        Qwen3-VL: consecutive ``tool`` messages are rendered as one
        ``user/tool_response`` segment, and a non-empty ``tools`` field can add
        a synthetic system segment.  We first parse the rendered role headers,
        align each rendered segment to one logical message (or a consecutive
        tool group), and only then apply the prompt/candidate policy.
        """
        input_ids = [int(token) for token in input_ids]
        loss_mask = [0.0] * len(input_ids)
        eos_id = self.im_end_id

        im_end_positions = [i for i, token in enumerate(input_ids) if token == eos_id]
        if not im_end_positions:
            return loss_mask

        role_ids = {
            "system": list(getattr(self, "system_ids", [])),
            "user": list(getattr(self, "user_ids", [])),
            "assistant": list(getattr(self, "assistant_ids", [])),
            "tool": list(getattr(self, "tool_ids", [])),
        }

        def rendered_role(start_pos: int, end_pos: int):
            """Read the role between <|im_start|> and the header newline."""
            im_start_pos = next(
                (
                    index
                    for index in range(start_pos, end_pos)
                    if input_ids[index] == self.im_start_id
                ),
                None,
            )
            if im_start_pos is None or self.nl_single_id is None:
                return None
            newline_pos = next(
                (
                    index
                    for index in range(im_start_pos + 1, end_pos)
                    if input_ids[index] == self.nl_single_id
                ),
                None,
            )
            if newline_pos is None:
                return None
            role_token_ids = input_ids[im_start_pos + 1 : newline_pos]
            for role, expected_ids in role_ids.items():
                if expected_ids and role_token_ids == expected_ids:
                    return role
            return None

        rendered_segments = []
        previous_end = -1
        for end_pos in im_end_positions:
            start_pos = previous_end + 1
            role = rendered_role(start_pos, end_pos)
            if role is None:
                logger.warning(
                    "[SFT] cannot identify rendered role for segment [%d, %d]; "
                    "dropping sample instead of applying an unsafe loss mask",
                    start_pos,
                    end_pos,
                )
                return loss_mask
            rendered_segments.append((start_pos, end_pos, role))
            previous_end = end_pos

        # Map rendered segments to logical messages.  An empty mapping denotes
        # the synthetic tools system prompt emitted before a user-first dialog.
        aligned_segments = []
        logical_index = 0
        for start_pos, end_pos, rendered_role_name in rendered_segments:
            if rendered_role_name == "system":
                if (
                    logical_index < len(all_messages)
                    and all_messages[logical_index].get("role") == "system"
                ):
                    message_indices = [logical_index]
                    logical_index += 1
                else:
                    # ``tools`` can create a system segment that is not present
                    # in prompt/candidates.  It must never contribute loss.
                    message_indices = []
            elif logical_index < len(all_messages) and all_messages[logical_index].get(
                "role"
            ) == "tool":
                if rendered_role_name not in ("user", "tool"):
                    logger.warning(
                        "[SFT] rendered tool segment has role %s; dropping sample",
                        rendered_role_name,
                    )
                    return loss_mask
                message_indices = []
                while (
                    logical_index < len(all_messages)
                    and all_messages[logical_index].get("role") == "tool"
                ):
                    message_indices.append(logical_index)
                    logical_index += 1
            else:
                if logical_index >= len(all_messages):
                    logger.warning(
                        "[SFT] rendered segments exceed logical messages; dropping sample"
                    )
                    return loss_mask
                expected_role = all_messages[logical_index].get("role")
                if rendered_role_name != expected_role:
                    logger.warning(
                        "[SFT] rendered/logical role mismatch: rendered=%s logical=%s; "
                        "dropping sample",
                        rendered_role_name,
                        expected_role,
                    )
                    return loss_mask
                message_indices = [logical_index]
                logical_index += 1
            aligned_segments.append((start_pos, end_pos, message_indices))

        if logical_index != len(all_messages):
            logger.warning(
                "[SFT] rendered segment count does not cover all logical messages "
                "(rendered=%d, logical=%d); dropping sample",
                len(rendered_segments),
                len(all_messages),
            )
            return loss_mask

        def message_should_learn(message_index: int) -> bool:
            message = all_messages[message_index]
            role = message.get("role")
            if message_index < len(prompt_messages):
                if role in ("user", "system", "tool"):
                    return bool(
                        labels
                        and message_index < len(labels)
                        and labels[message_index] == 1
                    )
                if role == "assistant":
                    return not (
                        labels
                        and message_index < len(labels)
                        and labels[message_index] == 0
                    )
                return False
            return role == "assistant"

        for start_pos, end_pos, message_indices in aligned_segments:
            if not message_indices:
                continue
            # A grouped tool segment can only be masked as a whole.  Preserve
            # the existing label semantics by enabling it if any grouped item
            # was explicitly marked learnable.
            should_learn = any(
                message_should_learn(message_index)
                for message_index in message_indices
            )
            if not should_learn:
                continue

            first_role = all_messages[message_indices[0]].get("role")
            if first_role == "assistant":
                # Skip <|im_start|>{role}\n, but include the first content token
                # and the assistant <|im_end|> target.  <think> itself is
                # excluded from loss; the reasoning text and </think> are kept.
                content_start = start_pos
                im_start_pos = next(
                    (
                        index
                        for index in range(start_pos, end_pos)
                        if input_ids[index] == self.im_start_id
                    ),
                    None,
                )
                if im_start_pos is not None and self.nl_single_id is not None:
                    newline_pos = next(
                        (
                            index
                            for index in range(im_start_pos + 1, end_pos)
                            if input_ids[index] == self.nl_single_id
                        ),
                        None,
                    )
                    if newline_pos is not None:
                        content_start = newline_pos + 1
                think_start_id = getattr(self, "think_start_id", None)
                for index in range(content_start, end_pos + 1):
                    if think_start_id is not None and input_ids[index] == think_start_id:
                        continue
                    loss_mask[index] = 1.0
            else:
                # User/system/tool labels, when explicitly enabled, do not
                # include their segment delimiter itself.
                for index in range(start_pos, end_pos):
                    loss_mask[index] = 1.0

        return loss_mask

    @staticmethod
    def _validate_sft_think_blocks(messages: list) -> None:
        """Reject assistant messages containing an unbalanced think block."""
        think_tag_pattern = re.compile(r"</?think>")
        for message_index, message in enumerate(messages):
            if message.get("role") != "assistant":
                continue
            content = message.get("content")
            if not isinstance(content, str):
                continue
            depth = 0
            for match in think_tag_pattern.finditer(content):
                if match.group(0) == "<think>":
                    depth += 1
                else:
                    depth -= 1
                    if depth < 0:
                        raise SkipSample(
                            f"assistant message {message_index} has </think> before <think>"
                        )
            if depth != 0:
                raise SkipSample(
                    f"assistant message {message_index} has an unclosed <think> block"
                )

    @staticmethod
    def _normalize_sft_messages(
        prompt_messages, candidate_messages, *, keep_image_url: bool, enable_think: bool = True
    ):
        """SFT 消息预处理（理解与纯文共用，唯一差别在 user/system 是否保留 image_url）。

        - assistant: 从 content（list 或 str）抽取所有 text，若 enable_think=True
          且有 reasoning_content 则拼为 `<think>\n{rc}\n</think>\n{text}`；
          enable_think=False 时丢弃 reasoning_content
        - tool:   content list → "\n"-join 的纯文本 string
        - user/system:
            keep_image_url=True  → 保留 content list（VL 模板自行处理 image_url）
            keep_image_url=False → 拍扁为 "\n"-join 的纯文本 string
        """
        all_messages = []
        for msg in list(prompt_messages) + list(candidate_messages):
            new_msg = dict(msg)
            role = new_msg.get("role")
            content = new_msg.get("content")
            if role == "assistant":
                if isinstance(content, list):
                    text_str = "".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and "text" in part
                    )
                else:
                    text_str = content if isinstance(content, str) else ""
                rc = new_msg.get("reasoning_content") or ""
                if rc and enable_think:
                    new_msg["content"] = f"<think>\n{rc}\n</think>\n{text_str}"
                elif enable_think and not rc:
                    if "<think>" in text_str:
                        new_msg["content"] = text_str
                    else:
                        new_msg["content"] = f"<think>\n\n</think>\n{text_str}"
                else:
                    new_msg["content"] = text_str
                new_msg.pop("reasoning_content", None)
            elif role == "tool":
                if isinstance(content, list):
                    new_msg["content"] = "\n".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and "text" in part
                    )
            else:
                # user / system
                if isinstance(content, list) and not keep_image_url:
                    new_msg["content"] = "\n".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                elif isinstance(content, list) and keep_image_url:
                    # Qwen VL templates consistently recognize ``type=image``;
                    # convert the dataset's common ``image_url`` spelling while
                    # retaining the original URL for templates that use it.
                    normalized_content = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            part = dict(part)
                            part["type"] = "image"
                            part.setdefault("image", part.get("image_url"))
                        normalized_content.append(part)
                    new_msg["content"] = normalized_content
            all_messages.append(new_msg)
        return all_messages

    @staticmethod
    def _render_vl_messages_fallback(messages, max_images: Optional[int] = None) -> str:
        """Render the minimal Qwen3-VL format when a tokenizer template misbehaves.

        Some locally cached templates do not recognize the dataset's
        ``image_url`` content shape and silently omit ``<|image_pad|>``.  The
        fallback keeps the same message order and emits one visual placeholder
        per image part. ``max_images`` limits this to the number of image
        tensors actually supplied to the processor, so assistant-only image
        annotations cannot shift the visual-token alignment.
        """
        rendered = []
        emitted_images = 0
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role", "")
            rendered.append(f"<|im_start|>{role}\n")
            content = message.get("content", "")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if (
                        part.get("type") in ("image", "image_url")
                        or "image" in part
                        or "image_url" in part
                    ):
                        if max_images is not None and emitted_images >= max_images:
                            continue
                        rendered.append(
                            "<|vision_start|><|image_pad|><|vision_end|>"
                        )
                        emitted_images += 1
                    elif isinstance(part.get("text"), str):
                        rendered.append(part["text"])
            elif isinstance(content, str):
                rendered.append(content)
            rendered.append("<|im_end|>\n")
        return "".join(rendered)

    def _encode_vl_fallback_text(self, text: str) -> List[int]:
        """Tokenize fallback text while preserving VL special-token IDs.

        A few offline tokenizer snapshots contain the chat template but omit
        the visual tokens from the tokenizer vocabulary.  Calling
        ``tokenizer.encode`` on those strings splits ``<|image_pad|>`` into
        ordinary subword IDs, which later makes the image mask disagree with
        ``image_grid_thw``.  Inject known IDs explicitly and tokenize only the
        surrounding natural-language spans.
        """
        special_ids = {
            "<|im_start|>": self.im_start_id,
            "<|im_end|>": self.im_end_id,
            "<|vision_start|>": self.image_start_id,
            "<|vision_end|>": self.image_end_id,
            "<|image_pad|>": self.image_token_id,
            "<|video_pad|>": self.video_token_id,
            "<time_token>": self.time_token_id,
        }
        pattern = re.compile(
            r"(<\|im_start\|>|<\|im_end\|>|<\|vision_start\|>|"
            r"<\|vision_end\|>|<\|image_pad\|>|<\|video_pad\|>|"
            r"<time_token>)"
        )
        token_ids: List[int] = []
        for part in pattern.split(text):
            if not part:
                continue
            token_id = special_ids.get(part)
            if token_id is not None:
                token_ids.append(int(token_id))
            else:
                token_ids.extend(
                    int(token)
                    for token in self.hf_tokenizer.encode(
                        part, add_special_tokens=False
                    )
                )
        return token_ids

    def _encode_sft_text(self, sample):
        """处理 task_type="sft_text" 样本：
        从 sample.raw_message 渲染 jinja chat template，tokenize，
        按 <|im_end|> 切段算 loss mask；超长直接丢弃（不切 chunk）。
        """
        # 优先用 VL 模板（与 Qwen3-VL backbone 预训练格式一致）；纯文本 backbone
        # （vl_chat_template 为 None）回退到 sft_chat_template。
        chat_template = self.vl_chat_template or self.sft_chat_template
        if chat_template is None:
            logger.warning("[SFT] chat template 未加载，跳过 sft_text 样本")
            raise SkipSample()

        data = getattr(sample, "raw_message", None)
        if not isinstance(data, dict):
            logger.warning(f"[SFT] raw_message 非 dict, key={sample.__key__}")
            raise SkipSample()

        prompt_messages = list(data.get("prompt", []))
        candidates = data.get("candidates", [])
        if not prompt_messages or not candidates or not candidates[0]:
            raise SkipSample()

        labels = list(data.get("labels", []))
        if labels and len(labels) != len(prompt_messages):
            logger.warning(
                f"[SFT] labels 长度({len(labels)}) != prompt 长度({len(prompt_messages)}), 忽略 labels, key={sample.__key__}"
            )
            labels = []

        all_messages = self._normalize_sft_messages(
            prompt_messages, candidates[0],
            keep_image_url=False, enable_think=self.enable_think
        )
        try:
            self._validate_sft_think_blocks(all_messages)
        except SkipSample as exc:
            logger.warning(
                "[SFT] dropping malformed think sample key=%s: %s",
                sample.__key__,
                exc,
            )
            raise

        temp_data = dict(data)
        temp_data["messages"] = all_messages
        temp_data["add_generation_prompt"] = False

        try:
            full_text = chat_template.render(temp_data)
        except Exception as e:
            logger.warning(f"[SFT] jinja render 失败: {e}, key={sample.__key__}")
            raise SkipSample()

        full_input_ids = self.hf_tokenizer.encode(full_text, add_special_tokens=False)

        # 超长直接丢弃
        if len(full_input_ids) > self.packing_seq_length:
            raise SkipSample()

        loss_mask_list = self._compute_sft_loss_mask(
            full_input_ids, all_messages, prompt_messages, labels
        )

        if not any(m > 0 for m in loss_mask_list):
            raise SkipSample()

        input_ids = np.array(full_input_ids, dtype=np.int64)
        loss_mask = np.array(loss_mask_list, dtype=np.float32)
        total_len = len(input_ids)
        if total_len == 0:
            return

        pad_id = self.pad_id

        # Labels: shifted next-token; loss_mask=0 → pad_id（batch 阶段会转为 -100）
        target = _build_next_token_targets(input_ids, loss_mask, pad_id)

        # 不做 chunk padding；batch 阶段会 pad 到 packing_seq_length
        seq_len = total_len
        image_input_mask = torch.zeros(seq_len, dtype=torch.bool)
        position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(3, -1).clone()
        cond_indices = create_sample_startend_row_indices(
            input_ids=torch.from_numpy(input_ids),
            img_start_id=self.image_start_id,
            img_end_id=self.image_end_id,
            bidirectional=False,
        )

        yield TransfusionTaskSample(
            __key__=sample.__key__,
            __subflavors__=sample.__subflavors__,
            imgs=[],
            image_thw_grids=[],
            image_input_mask=image_input_mask,
            total_img_und_mask=torch.empty(0, dtype=torch.bool),
            image_generate_mask=torch.empty(0, dtype=torch.bool),
            image_understand_mask=torch.empty(0, dtype=torch.bool),
            image_gen_seq_lens=[],
            videos=[],
            video_input_mask=torch.zeros(seq_len, dtype=torch.bool),
            task_type=sample.task_type,
            text=torch.from_numpy(input_ids),
            target=torch.from_numpy(target),
            total_len=total_len,
            position_ids=position_ids,
            cond_startend_row_indices=cond_indices,
        )

    def _encode_sft_image_und(self, sample, processed_vision):
        """处理 task_type="sft_image_und" 样本：
        从 sample.raw_message 渲染 Qwen3-VL chat template，tokenize，
        把每个 <|image_pad|> 扩展为 N 个 (N = 该图 merged token 数)，
        按 <|im_end|> 切段计算 loss mask；超长直接丢弃。
        """
        if self.vl_chat_template is None:
            logger.warning("[VL-SFT] Qwen3-VL chat template 未加载，跳过 sft_image_und 样本")
            raise SkipSample()

        data = getattr(sample, "raw_message", None)
        if not isinstance(data, dict):
            logger.warning(f"[VL-SFT] raw_message 非 dict, key={sample.__key__}")
            raise SkipSample()

        prompt_messages = list(data.get("prompt", []))
        candidates = data.get("candidates", [])
        if not prompt_messages or not candidates or not candidates[0]:
            raise SkipSample()

        labels = list(data.get("labels", []))
        if labels and len(labels) != len(prompt_messages):
            logger.warning(
                f"[VL-SFT] labels 长度({len(labels)}) != prompt 长度({len(prompt_messages)}), "
                f"忽略 labels, key={sample.__key__}"
            )
            labels = []

        # ---- 视觉特征 ----
        image_inputs = (processed_vision or {}).get("image_inputs") or {}
        image_grid_thw = (processed_vision or {}).get("image_grid_thw")
        image_grid_thw_ori = image_grid_thw.clone() if image_grid_thw is not None else None
        if image_grid_thw is not None:
            image_grid_thw[..., 1] = image_grid_thw[..., 1] // self.merge_size
            image_grid_thw[..., 2] = image_grid_thw[..., 2] // self.merge_size
        pixel_values = image_inputs.get("pixel_values") if image_inputs else None

        # 每张图 merge 后 token 数（与 _encode_understanding 中 image_patch_counts 一致）
        if image_grid_thw is not None:
            if isinstance(image_grid_thw, np.ndarray):
                thw_arr = image_grid_thw if image_grid_thw.ndim == 2 else image_grid_thw[None, :]
                image_patch_counts = [int(np.prod(thw_arr[i])) for i in range(thw_arr.shape[0])]
            elif isinstance(image_grid_thw, torch.Tensor):
                thw_arr = image_grid_thw if image_grid_thw.ndim == 2 else image_grid_thw.unsqueeze(0)
                image_patch_counts = [int(thw_arr[i].prod().item()) for i in range(thw_arr.shape[0])]
            else:
                image_patch_counts = []
        else:
            image_patch_counts = []

        # ---- 预处理 messages（与 sft_text 共用 helper，唯一差别：保留 user/system 中
        # 的 image_url，让 Qwen3-VL 模板自行展开为 <|vision_start|><|image_pad|><|vision_end|>）----
        all_messages = self._normalize_sft_messages(
            prompt_messages, candidates[0],
            keep_image_url=True, enable_think=self.enable_think
        )
        try:
            self._validate_sft_think_blocks(all_messages)
        except SkipSample as exc:
            logger.warning(
                "[VL-SFT] dropping malformed think sample key=%s: %s",
                sample.__key__,
                exc,
            )
            raise

        temp_data = dict(data)
        temp_data["messages"] = all_messages
        temp_data["add_generation_prompt"] = False
        temp_data.setdefault("add_vision_id", False)

        try:
            full_text = self.vl_chat_template.render(temp_data)
        except Exception as e:
            logger.warning(f"[VL-SFT] jinja render 失败: {e}, key={sample.__key__}")
            raise SkipSample()

        full_input_ids = self.hf_tokenizer.encode(full_text, add_special_tokens=False)

        # ---- 把每个 <|image_pad|>（单 token）扩展为 num_patches 个 image_pad ----
        # 模板每张图只产出一个 <|image_pad|>，需要按该图 merge 后的 token 数复制。
        image_token_id = self.image_token_id
        num_pad_in_text = sum(1 for t in full_input_ids if t == image_token_id)
        if num_pad_in_text != len(image_patch_counts):
            # A cached/custom template can render successfully but omit visual
            # placeholders. Retry once with the canonical Qwen3-VL rendering.
            fallback_text = self._render_vl_messages_fallback(
                all_messages, max_images=len(image_patch_counts)
            )
            fallback_input_ids = self._encode_vl_fallback_text(fallback_text)
            fallback_num_pad = sum(
                1 for token_id in fallback_input_ids if token_id == image_token_id
            )
            if fallback_num_pad == len(image_patch_counts):
                full_text = fallback_text
                full_input_ids = fallback_input_ids
                num_pad_in_text = fallback_num_pad
                logger.debug(
                    "[VL-SFT] using canonical fallback template for key=%s",
                    sample.__key__,
                )
            else:
                n_img = len(image_patch_counts)
                logger.warning(
                    f"[VL-SFT] 渲染后 image_pad 数({num_pad_in_text})"
                    f" != 图片数({n_img}), fallback={fallback_num_pad}, key={sample.__key__}"
                )
                raise SkipSample()

        if num_pad_in_text > 0:
            expanded = []
            img_iter = iter(image_patch_counts)
            for tok in full_input_ids:
                if tok == image_token_id:
                    expanded.extend([image_token_id] * next(img_iter))
                else:
                    expanded.append(tok)
            full_input_ids = expanded

        # 超长直接丢弃
        if len(full_input_ids) > self.packing_seq_length:
            raise SkipSample()

        # ---- 计算 loss mask（沿用文本 SFT 逻辑） ----
        loss_mask_list = self._compute_sft_loss_mask(
            full_input_ids, all_messages, prompt_messages, labels
        )
        if not any(m > 0 for m in loss_mask_list):
            raise SkipSample()

        input_ids = np.array(full_input_ids, dtype=np.int64)
        loss_mask = np.array(loss_mask_list, dtype=np.float32)
        total_len = len(input_ids)
        if total_len == 0:
            return

        pad_id = self.pad_id

        # Labels: shifted next-token; loss_mask=0 → pad_id（batch 阶段会转为 -100）
        target = _build_next_token_targets(input_ids, loss_mask, pad_id)

        # ---- 构建图像/视觉相关掩码 ----
        seq_len = total_len
        image_input_mask = torch.from_numpy(input_ids == image_token_id)
        num_image_tokens = int(image_input_mask.sum().item())
        image_generate_mask = torch.zeros(num_image_tokens, dtype=torch.bool)
        image_understand_mask = torch.ones(num_image_tokens, dtype=torch.bool)
        total_img_und_mask = torch.ones(num_image_tokens, dtype=torch.bool)

        # ---- 3D M-RoPE position_ids（理解任务，统一调 get_rope_index） ----
        input_ids_tensor = torch.from_numpy(input_ids).unsqueeze(0)  # [1, L]
        if image_grid_thw_ori is not None:
            if isinstance(image_grid_thw_ori, np.ndarray):
                if image_grid_thw_ori.ndim == 1:
                    thw_for_rope = torch.from_numpy(image_grid_thw_ori).unsqueeze(0)
                else:
                    thw_for_rope = torch.from_numpy(image_grid_thw_ori)
            elif isinstance(image_grid_thw_ori, torch.Tensor):
                thw_for_rope = (
                    image_grid_thw_ori.unsqueeze(0)
                    if image_grid_thw_ori.ndim == 1 else image_grid_thw_ori
                )
            else:
                thw_for_rope = None
        else:
            thw_for_rope = None

        position_ids, _ = get_rope_index(
            spatial_merge_size=self.merge_size,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
            vision_start_token_id=self.image_start_id,
            input_ids=input_ids_tensor,
            image_grid_thw=thw_for_rope,
            video_grid_thw=None,
            attention_mask=None,
        )
        position_ids = position_ids[:, 0, :]  # [3, 1, L] -> [3, L]

        # ---- image_thw_grids（merge 后） ----
        image_thw_final = []
        if image_grid_thw_ori is not None:
            if isinstance(image_grid_thw_ori, np.ndarray):
                if image_grid_thw_ori.ndim == 1:
                    image_thw_final = [torch.from_numpy(image_grid_thw_ori)]
                else:
                    image_thw_final = [
                        torch.from_numpy(image_grid_thw_ori[i])
                        for i in range(image_grid_thw_ori.shape[0])
                    ]
            elif isinstance(image_grid_thw_ori, torch.Tensor):
                if image_grid_thw_ori.ndim == 1:
                    image_thw_final = [image_grid_thw_ori]
                else:
                    image_thw_final = [
                        image_grid_thw_ori[i] for i in range(image_grid_thw_ori.shape[0])
                    ]

        cond_indices = create_sample_startend_row_indices(
            input_ids=torch.from_numpy(input_ids),
            img_start_id=self.image_start_id,
            img_end_id=self.image_end_id,
            bidirectional=False,
        )

        yield TransfusionTaskSample(
            __key__=sample.__key__,
            __subflavors__=sample.__subflavors__,
            imgs=pixel_values if pixel_values is not None else [],
            image_thw_grids=image_thw_final,
            image_input_mask=image_input_mask,
            total_img_und_mask=total_img_und_mask,
            image_generate_mask=image_generate_mask,
            image_understand_mask=image_understand_mask,
            image_gen_seq_lens=[],
            videos=[],
            video_input_mask=torch.zeros(seq_len, dtype=torch.bool),
            task_type=sample.task_type,
            text=torch.from_numpy(input_ids),
            target=torch.from_numpy(target),
            total_len=total_len,
            position_ids=position_ids,
            cond_startend_row_indices=cond_indices,
        )

    @staticmethod
    def _concat_diff_loss_token_weights(samples) -> Optional[torch.Tensor]:
        """拼接逐 token diff loss 权重; 无权重的样本补 1, 全部无权重时返回 None。"""
        if all(getattr(s, "diff_loss_token_weight", None) is None for s in samples):
            return None
        weights = []
        for s in samples:
            seq_lens = s.image_gen_seq_lens if s.image_gen_seq_lens is not None else []
            num_tokens = int(sum(int(x) for x in seq_lens))
            w = getattr(s, "diff_loss_token_weight", None)
            if w is None:
                w = torch.ones(num_tokens, dtype=torch.float32)
            elif w.numel() != num_tokens:
                raise ValueError(
                    f"diff_loss_token_weight length {w.numel()} != image tokens {num_tokens} "
                    f"for __key__={s.__key__}"
                )
            weights.append(w)
        return torch.cat(weights) if weights else None

    @stateless(restore_seeds=True)
    def select_samples_to_pack(self, samples: List[TransfusionTaskSample]) -> List[List[TransfusionTaskSample]]:
        """
        按任务类型分组并打包样本。

        确保返回的每组样本都是同一模态，这样后续 batch 时不会混合不同模态。
        """
        # 1. 按任务类型把样本分流到不同的桶里，避免交叉污染
        task_groups = defaultdict(list)
        for s in samples:
            t_type = getattr(s, "task_type", "unknown")
            task_groups[t_type].append(s)

        packed_groups = []

        if not self.is_packing_enabled:
            # 非 packing 模式: 每个样本单独成组，但仍按任务类型排序
            # 这样相邻的样本会是同一模态，有助于后续 batch 时按模态分组
            for task_type, group_samples in task_groups.items():
                for s in group_samples:
                    packed_groups.append([s])
            return packed_groups

        # 2. 在各自的桶内独立进行背包打包
        for task_type, group_samples in task_groups.items():
            lengths = [s.total_len for s in group_samples]
            groups = greedy_knapsack(lengths, group_samples, self.packing_seq_length)
            # greedy_knapsack 按长度有序地产出 pack。若所有 rank/worker 都按此
            # 顺序消费，会形成同步的图片数锯齿：长样本 pack 用完后才轮到能
            # 容纳更多图片的短样本 pack。使用 Energon 可恢复 seed 打散 pack
            # 顺序，只改变消费顺序，不改变 pack 内容或样本配比。
            random.shuffle(groups)
            packed_groups.extend(groups)
        return packed_groups

    @stateless
    def pack_selected_samples(self, samples: List[TransfusionTaskSample]) -> TransfusionTaskSample:
        if not self.is_packing_enabled:
            raise RuntimeError("pack_selected_samples 被调用，但 Packing 未开启")

        # 提取共同的 task_type
        task_type = getattr(samples[0], "task_type", "unknown")
        # 准备拼接
        packed_texts = [s.text for s in samples]
        packed_targets = [s.target for s in samples]

        packed_imgs = [s.imgs for s in samples if s.imgs is not None and len(s.imgs) > 0]
        packed_image_thw_grids = [
            s.image_thw_grids for s in samples if s.image_thw_grids is not None and len(s.image_thw_grids) > 0
        ]
        packed_image_input_masks = [s.image_input_mask for s in samples]

        packed_image_generate_masks = [
            s.image_generate_mask
            for s in samples
            if s.image_generate_mask is not None and len(s.image_generate_mask) > 0
        ]
        packed_image_understand_masks = [
            s.image_understand_mask
            for s in samples
            if s.image_understand_mask is not None and len(s.image_understand_mask) > 0
        ]
        packed_total_img_und_mask = [
            s.total_img_und_mask for s in samples if s.total_img_und_mask is not None and len(s.total_img_und_mask) > 0
        ]
        packed_image_gen_seq_lens = []
        for s in samples:
            if s.image_gen_seq_lens is not None and len(s.image_gen_seq_lens) > 0:
                packed_image_gen_seq_lens.extend(s.image_gen_seq_lens)
        packed_cheers_noise_flags = []
        for s in samples:
            if s.cheers_noise_flags is not None and len(s.cheers_noise_flags) > 0:
                packed_cheers_noise_flags.extend(s.cheers_noise_flags)
        packed_diff_loss_token_weight = self._concat_diff_loss_token_weights(samples)
        # 物理张量拼接 (Torch)
        packed_text = torch.cat(packed_texts, dim=0)
        packed_target = torch.cat(packed_targets, dim=0)
        packed_image_input_mask = torch.cat(packed_image_input_masks, dim=0)
        # 物理张量拼接 (Numpy)
        final_image_thw_grids = (
            np.concatenate(packed_image_thw_grids, axis=0) if packed_image_thw_grids else np.array([])
        )
        # 拼接生成专属掩码
        final_image_generate_mask = (
            torch.cat(packed_image_generate_masks, dim=0)
            if packed_image_generate_masks
            else torch.empty(0, dtype=torch.bool)
        )
        # 拼接理解专属掩码
        final_image_understand_mask = (
            torch.cat(packed_image_understand_masks, dim=0)
            if packed_image_understand_masks
            else torch.empty(0, dtype=torch.bool)
        )
        final_total_img_und_mask = (
            torch.cat(packed_total_img_und_mask, dim=0)
            if packed_total_img_und_mask
            else torch.empty(0, dtype=torch.bool)
        )

        # 拼接 position_ids: 直接 concat，每个 sample 的 position_ids 保持独立
        # (cu_seqlens 已标记 sample 边界，不需要 offset)
        packed_position_ids_list = [s.position_ids for s in samples if s.position_ids is not None]
        if packed_position_ids_list:
            packed_position_ids = torch.cat(packed_position_ids_list, dim=1)
        else:
            packed_position_ids = None

        # 拼接 startend_row_indices: 每个样本的 indices 需要偏移
        # 由于 packing 会把多个样本拼接成一个序列，需要调整每个样本内的索引
        packed_cond_indices_list = []
        offset = 0
        for s in samples:
            if s.cond_startend_row_indices is not None:
                # cond_startend_row_indices: [1, L, 2], 需要偏移 offset
                cond_idx = s.cond_startend_row_indices.clone()
                # LTS (第0列) 和 UTE (第1列) 都需要加上 offset
                # 但是 LTS = L 表示"全可见"，不需要偏移；只偏移实际的行索引
                # 实际上 LTS 和 UTE 都是行索引，拼接时需要整体偏移
                cond_idx = cond_idx + offset
                packed_cond_indices_list.append(cond_idx[0])  # [L, 2]
            offset += s.total_len

        final_cond_indices = None
        if packed_cond_indices_list:
            final_cond_indices = torch.cat(packed_cond_indices_list, dim=0).unsqueeze(0)  # [1, total_L, 2]

        return TransfusionTaskSample(
            __key__="|".join([s.__key__ for s in samples]),
            __subflavors__=samples[0].__subflavors__,
            imgs=torch.cat(packed_imgs, dim=0) if packed_imgs else None,
            videos=None,
            image_thw_grids=final_image_thw_grids,
            image_input_mask=packed_image_input_mask,
            video_input_mask=torch.zeros_like(packed_image_input_mask),
            text=packed_text,
            target=packed_target,
            total_len=len(packed_text),
            total_img_und_mask=final_total_img_und_mask,
            image_generate_mask=final_image_generate_mask,
            image_understand_mask=final_image_understand_mask,
            image_gen_seq_lens=packed_image_gen_seq_lens,
            task_type=task_type,
            position_ids=packed_position_ids,
            cheers_noise_flags=packed_cheers_noise_flags if packed_cheers_noise_flags else None,
            diff_loss_token_weight=packed_diff_loss_token_weight,
            cond_startend_row_indices=final_cond_indices,
            packed_sample_lens=[s.total_len for s in samples],
        )
