"""
多模态数据清洗模块 (Data Cooker)

该模块负责将原始的多模态数据清洗为统一的 RawMultimodalSample 格式，
充当 Transfusion 训练流程中的数据处理入口。

主要组件:
    - BaseCooker: 提取公用的底层多媒体解析逻辑的基类
    - GenerationCooker: 处理图像/视频生成任务的数据清洗
    - UnderstandingCooker: 处理多模态理解/VQA/对话任务的数据清洗
    - COOKER_REGISTRY: 任务类型与 Cooker 的动态注册表
    - cook_multimodal_sample: 统一的数据清洗入口 (Dispatcher)

图片全部从本地读取 (本地路径 / shard 内嵌字节 / 已解码数组)，
详见 data/transfusion/image_io.py 与 docs/DATA.md。
"""

from typing import Dict, List, Union
from PIL import Image
import logging
import numpy as np
import torch
from dataclasses import dataclass

from megatron.energon.flavors.base_dataset import Sample
from megatron.energon.task_encoder.cooking import basic_sample_keys
from megatron.energon.wrappers import SkipSample

from data.transfusion.image_io import (
    collect_image_sources,
    decode_task_type,
    load_images,
    source_image_is_too_large as _source_image_is_too_large,
    source_image_pixel_limit as _source_image_pixel_limit,
)

logger = logging.getLogger(__name__)


@dataclass
class RawMultimodalSample(Sample):
    """
    全能多模态原始数据结构。
    充当 Dispatcher（路由器）的输入载体。
    """

    __key__: str
    __subflavors__: Dict

    # ==========================================
    # 1. 媒体载荷
    # ==========================================
    imgs: List[Image.Image]
    videos: List[torch.Tensor | list[Image.Image]]

    # ==========================================
    # 2. 路由通行证
    # ==========================================
    task_type: str  # 必须字段！例如: "understanding", "generation", "editing"

    # ==========================================
    # 3. 文本载荷 (多态设计)
    # ==========================================
    # 如果是纯预训练，它是 List[str] ("这是一只猫", "<image>", "...")
    # 如果是 SFT/VQA/T2I，它是多轮对话 List[Dict] ([{"role": "user", "content": "..."}, ...])
    text: Union[List[str], List[Dict]]

    # ==========================================
    # 4. 训练掩码 (预训练专用)
    # ==========================================
    # 与 text 列表一一对应，标记每个片段是否参与训练
    # 1=参与训练, 0=跳过（图片占位符或 masked 文本）
    mask: List[int] = None

    raw_message: dict = None

    # Optional structured visual annotations already spliced into an Energon
    # sample.  Generation/editing encoders place these inside the assistant
    # turn; SFT understanding keeps its input struct in reasoning_content.
    input_struct: str = None
    output_struct: str = None


# ==========================================
# 1. 定义基类：提取公用的底层多媒体解析逻辑
# ==========================================
class BaseCooker:
    """
    多模态数据清洗基类。
    提供所有数据类型都通用的底层解析方法。
    """

    def cook(self, sample: dict) -> RawMultimodalSample:
        """子类必须实现具体的清洗逻辑"""
        raise NotImplementedError("Subclasses must implement the cook method.")

    @staticmethod
    def _image_root(sample: dict):
        """Per-dataset image root: ``subflavors.image_root`` in the Metadataset YAML."""
        subflavors = sample.get("__subflavors__") or {}
        if isinstance(subflavors, dict):
            return subflavors.get("image_root")
        return None

    def _parse_images(self, sample: dict, max_pixels: int = None):
        try:
            imgs = collect_image_sources(sample)
        except Exception as error:
            logger.warning("Skipping sample with undecodable image list: %s", error)
            raise SkipSample()
        if not imgs:
            return None

        if isinstance(imgs[0], np.ndarray):
            parsed_images = []
            for image_index, image_array in enumerate(imgs):
                if not isinstance(image_array, np.ndarray) or image_array.ndim < 2:
                    raise SkipSample()
                height, width = image_array.shape[:2]
                if _source_image_is_too_large(width, height, max_pixels):
                    logger.warning(
                        "Skipping oversized array image index=%d, size=%dx%d, "
                        "limit_pixels=%d",
                        image_index,
                        width,
                        height,
                        _source_image_pixel_limit(max_pixels),
                    )
                    raise SkipSample()
                parsed_images.append(Image.fromarray(image_array).convert("RGB"))
            return parsed_images

        # Local paths and/or embedded encoded bytes.
        loaded = load_images(
            imgs, max_pixels=max_pixels, image_root=self._image_root(sample)
        )
        if loaded is None:
            # A partial image list can silently misalign image tokens and
            # payloads. Skip the complete sample instead.
            raise SkipSample()
        return loaded


# ==========================================
# 2. 定义具体的清洗器 (策略实现)
# ==========================================
class EditingCooker(BaseCooker):
    """
    专门负责处理【图像/视频编辑】任务的数据清洗，包含
    1. 单图生单图
    2. 单图生多图
    3. 多图生单图
    4. 多图生多图
    5. 思考式生成
    6. 交错式生成
    """

    def cook(self, sample: dict) -> RawMultimodalSample:
        text = sample["json"]["text"]
        mask = sample["json"]["mask"]
        input_struct = sample["json"].get("input_struct")
        output_struct = sample["json"].get("output_struct")

        if not isinstance(text, list) or not isinstance(mask, list):
            raise SkipSample()
        if len(mask) != len(text):
            raise SkipSample()
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in (0, 1)
            for value in mask
        ):
            raise SkipSample()
        if not any(
            fragment == "<image>" and mask[index] == 1
            for index, fragment in enumerate(text)
        ):
            raise SkipSample()

        # 编辑样本依赖图片顺序区分参考图和目标图。任意图片读取失败都会
        # 缩短 imgs 并导致后续图片错位，因此必须整条跳过。
        imgs = self._parse_images(sample)
        num_image_placeholders = sum(
            1 for fragment in text if fragment == "<image>"
        )
        if imgs is None or len(imgs) != num_image_placeholders:
            raise SkipSample()

        return RawMultimodalSample(
            **basic_sample_keys(sample),
            imgs=imgs,
            videos=None,
            task_type="editing",
            text=text,
            mask=mask,
            input_struct=input_struct,
            output_struct=output_struct,
        )


class InterleavedCooker(BaseCooker):
    """【图文交错生成】assistant 输出同时含文本和图像。

    json: {"text": [...], "mask": [...]}，二者等长；mask=0 为 user 片段，mask=1 为
    assistant 片段。"<image>" 片段按顺序对应 jpgs，mask=1 的图是生成目标。
    要求至少有一张生成图和一段 assistant 文本。
    """

    def cook(self, sample: dict) -> RawMultimodalSample:
        text = sample["json"].get("text")
        mask = sample["json"].get("mask")
        if not isinstance(text, list) or not isinstance(mask, list) or len(text) != len(mask):
            raise SkipSample()
        if any(not isinstance(fragment, str) for fragment in text):
            raise SkipSample()
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1)
            for value in mask
        ):
            raise SkipSample()
        assistant = [fragment for fragment, value in zip(text, mask) if value == 1]
        if "<image>" not in assistant or not any(
            fragment != "<image>" and fragment.strip() for fragment in assistant
        ):
            raise SkipSample()

        # 任意图片读取失败都会让后续图片错位，整条跳过。
        imgs = self._parse_images(sample)
        num_image_placeholders = sum(1 for fragment in text if fragment == "<image>")
        if imgs is None or len(imgs) != num_image_placeholders:
            raise SkipSample()

        return RawMultimodalSample(
            **basic_sample_keys(sample),
            imgs=imgs,
            videos=None,
            task_type="interleaved",
            text=text,
            mask=mask,
        )


class GenerationCooker(BaseCooker):
    """专门负责处理【图像/视频生成】任务的数据清洗（ViT 模式）"""

    def cook(
        self, sample: dict, max_native_pixels: int = None
    ) -> RawMultimodalSample:
        text = sample["json"]["text"]
        mask = sample["json"]["mask"]
        output_struct = sample["json"].get("output_struct")

        # 兼容 SFT 多 prompt 格式:
        # text = ["prompt1", "prompt2", ...], mask = [0, 1]
        # 此时随机选一个 prompt，构造为 [prompt, "<image>"] + mask=[0, 1]
        if (isinstance(text, list) and len(text) > 0
                and isinstance(mask, list) and mask == [0, 1]
                and "<image>" not in text):
            import random
            chosen_prompt = random.choice(text)
            text = [chosen_prompt, "<image>"]
            mask = [0, 1]

        # ViT 模式: 读取图片，后续在 encoder 阶段过 ViT
        imgs = self._parse_images(sample, max_pixels=max_native_pixels)
        if not isinstance(text, list):
            raise SkipSample()
        num_image_placeholders = sum(
            1 for fragment in text if fragment == "<image>"
        )
        if (
            imgs is None
            or num_image_placeholders == 0
            or len(imgs) != num_image_placeholders
        ):
            raise SkipSample()

        return RawMultimodalSample(
            **basic_sample_keys(sample),
            imgs=imgs,
            videos=None,
            task_type="generation",
            text=text,
            mask=mask,
            output_struct=output_struct,
        )


class MessageCooker(BaseCooker):
    """
    专门负责处理【message 文本预训练】任务的数据清洗。

    数据格式:
    - text: List[str], len(text) = 2, 第一部分为 input，第二部分为 output
    - mask: List[int], len(mask) = 2, mask = [0, 1]，表示第一部分不参与训练，第二部分参与训练
    """

    def cook(self, sample: dict) -> RawMultimodalSample:
        json_data = sample.get("json", {})
        text = json_data.get("text", None)
        mask = json_data.get("mask", None)

        # 校验数据格式
        if text is None or not isinstance(text, list) or len(text) != 2:
            logger.warning(f"[MessageCooker] Invalid text format, expected list with len=2, got: {type(text)}")
            raise SkipSample()

        if mask is None:
            mask = [0, 1]  # 默认 mask
        elif not isinstance(mask, list) or len(mask) != 2:
            logger.warning(f"[MessageCooker] Invalid mask format, expected list with len=2, got: {type(mask)}")
            raise SkipSample()

        # 跳过空文本
        if not text[0] and not text[1]:
            raise SkipSample()

        return RawMultimodalSample(
            **basic_sample_keys(sample),
            imgs=None,
            videos=None,
            task_type="message",
            text=text,
            mask=mask,
        )


class TextCooker(BaseCooker):
    """
    专门负责处理【纯文本预训练】任务的数据清洗，支持流式读取。

    流式读取策略:
    - 优先从 sample["text"] 流式获取原始字节流，按需 decode
    - 回退到 sample["json"]["text"] 结构化格式
    - 逐片段处理，避免一次性加载超长文本到内存
    """

    def cook(self, sample: dict) -> RawMultimodalSample:
        # ---- 流式读取: 优先从 "text" 字段获取原始字节流 ----
        raw_text = sample.get("text", None)
        if raw_text is not None:
            # 流式获取的文本通常是 bytes 格式 (webdataset)
            if isinstance(raw_text, bytes):
                raw_text = raw_text.decode("utf-8")
            if isinstance(raw_text, str):
                text = [raw_text]
                mask = [1]
            elif isinstance(raw_text, list):
                text = raw_text
                mask = [1] * len(text)
            else:
                logger.warning(f"[TextCooker] Unexpected text type: {type(raw_text)}, skipping")
                raise SkipSample()
        else:
            # ---- 回退到 json 结构化格式 ----
            json_data = sample.get("json", {})
            text = json_data.get("text", None)
            if text is None:
                raise SkipSample()
            if isinstance(text, str):
                text = [text]
                mask = [1]
            elif isinstance(text, list):
                mask = json_data.get("mask", [1] * len(text))
            else:
                raise SkipSample()

        # 跳过空文本
        if not text or all(not t.strip() for t in text if isinstance(t, str)):
            raise SkipSample()

        return RawMultimodalSample(
            **basic_sample_keys(sample),
            imgs=None,
            videos=None,
            task_type="text",
            text=text,
            mask=mask,
        )


class SftTextCooker(BaseCooker):
    """
    专门负责处理【SFT 纯文本】任务的数据清洗（原始 message 格式）。

    数据格式（passthrough，见 docs/DATA.md）:
        sample["json"]     : raw JSON（含 prompt/candidates/tools/options/labels/...）
        sample["task_type"]: "sft_text"

    与 MessageCooker 的区别：
        MessageCooker 期望 text=List[str](len=2) + mask=[0,1] 的预渲染格式（pretrain）
        SftTextCooker 透传原始 dict 到 raw_message，由 task encoder 用 jinja 模板渲染
    """

    def cook(self, sample: dict) -> RawMultimodalSample:
        import json as _json

        json_data = sample.get("json", {})
        if isinstance(json_data, bytes):
            try:
                json_data = _json.loads(json_data.decode("utf-8"))
            except Exception:
                raise SkipSample()
        elif isinstance(json_data, str):
            try:
                json_data = _json.loads(json_data)
            except Exception:
                raise SkipSample()

        if not isinstance(json_data, dict):
            raise SkipSample()

        prompt = json_data.get("prompt")
        candidates = json_data.get("candidates")
        if not prompt or not candidates or not candidates[0]:
            raise SkipSample()

        return RawMultimodalSample(
            **basic_sample_keys(sample),
            imgs=None,
            videos=None,
            task_type="sft_text",
            text=None,
            mask=None,
            raw_message=json_data,
        )


class SftImageUndCooker(BaseCooker):
    """
    专门负责处理【多模态理解 SFT】任务的数据清洗（图像 + 多轮对话，passthrough）。

    数据格式（见 docs/DATA.md）:
        sample["json"]     : raw JSON（含 prompt/candidates/labels/tools/...，每个 user.content
                             为 list，可能混合 {type:"text"} 与 {type:"image_url"} 元素）
        sample["task_type"]: "sft_image_und"
        sample["jpgs"]     : JSON List[str]，按 prompt 内 image_url 出现顺序的本地图片路径

    与 SftTextCooker 的区别：携带图像；与 UnderstandingCooker 的区别：text/mask 不预渲染，
    保留原始 message dict，由 task encoder 用 Qwen3-VL chat_template.jinja 渲染。
    """

    def cook(self, sample: dict) -> RawMultimodalSample:
        import json as _json

        json_data = sample.get("json", {})
        if isinstance(json_data, bytes):
            try:
                json_data = _json.loads(json_data.decode("utf-8"))
            except Exception:
                raise SkipSample()
        elif isinstance(json_data, str):
            try:
                json_data = _json.loads(json_data)
            except Exception:
                raise SkipSample()

        if not isinstance(json_data, dict):
            raise SkipSample()

        prompt = json_data.get("prompt")
        candidates = json_data.get("candidates")
        if not prompt or not candidates or not candidates[0]:
            raise SkipSample()

        # 数据转换阶段将 prompt 内的图片路径写入 ``jpgs``，因此这里必须
        # 按 prompt 的图片数量校验；candidate 中的 assistant 图片不会进入
        # encoder 的视觉输入。
        n_image_urls = 0
        for msg in prompt:
            if not isinstance(msg, dict):
                continue
            c = msg.get("content")
            if isinstance(c, list):
                for item in c:
                    if (
                        isinstance(item, dict)
                        and (
                            item.get("type") in ("image", "image_url")
                            or "image" in item
                            or "image_url" in item
                        )
                    ):
                        n_image_urls += 1

        imgs = self._parse_images(sample) if n_image_urls > 0 else None
        if n_image_urls > 0 and (imgs is None or len(imgs) != n_image_urls):
            # 读取失败 / 图片数不一致：跳过，避免 token 与图片错位
            raise SkipSample()

        return RawMultimodalSample(
            **basic_sample_keys(sample),
            imgs=imgs,
            videos=None,
            task_type="sft_image_und",
            text=None,
            mask=None,
            raw_message=json_data,
        )


class UnderstandingCooker(BaseCooker):
    """专门负责处理【多模态理解/预训练】任务的数据清洗"""

    def cook(self, sample: dict) -> RawMultimodalSample:
        # 预训练数据格式: json 包含 {"text": List[str], "mask": List[int]}
        json_data = sample.get("json", {})
        if not isinstance(json_data, dict):
            raise SkipSample()

        # conversations/messages 属于 SFT 格式，应由 sft_image_und cooker
        # 处理。理解预训练流只接受逐片段 text/mask，避免在 encoder 中晚崩溃。
        text = json_data.get("text")
        if not isinstance(text, list) or not text:
            raise SkipSample()
        if any(not isinstance(fragment, str) for fragment in text):
            raise SkipSample()

        mask = json_data.get("mask")
        if mask is None:
            mask = [1] * len(text)
        elif not isinstance(mask, list):
            raise SkipSample()
        if len(mask) != len(text):
            raise SkipSample()
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in (0, 1)
            for value in mask
        ):
            raise SkipSample()
        if not any(
            value == 1 and fragment and fragment != "<image>"
            for fragment, value in zip(text, mask)
        ):
            # Understanding CE requires at least one trainable text fragment.
            raise SkipSample()

        # Validate metadata before image I/O as well.
        try:
            task_type = decode_task_type(
                sample.get("task_type", "understanding"), ("understanding",)
            )
        except Exception:
            raise SkipSample()
        if task_type != "understanding":
            raise SkipSample()

        num_image_placeholders = sum(
            fragment == "<image>" for fragment in text
        )

        # Check the raw count before image I/O so a known-bad sample is rejected
        # cheaply. Recheck the parsed count afterwards to catch read failures.
        try:
            raw_imgs = collect_image_sources(sample)
        except Exception:
            raise SkipSample()
        raw_image_count = len(raw_imgs) if raw_imgs else 0
        if raw_image_count != num_image_placeholders:
            raise SkipSample()
        if raw_image_count and not (
            all(isinstance(image, (str, bytes)) for image in raw_imgs)
            or all(isinstance(image, np.ndarray) for image in raw_imgs)
        ):
            raise SkipSample()
        image_sample = sample
        if raw_image_count and isinstance(sample.get("jpgs"), (bytes, bytearray)):
            # Hand the decoded list on so it is not decoded twice.
            image_sample = dict(sample)
            image_sample["jpgs"] = raw_imgs

        imgs = self._parse_images(image_sample) if raw_image_count else None
        num_imgs = len(imgs) if imgs else 0
        if num_imgs != num_image_placeholders:
            raise SkipSample()

        return RawMultimodalSample(
            **basic_sample_keys(sample),
            imgs=imgs,
            videos=None,
            task_type=task_type,
            text=text,
            mask=mask,
        )


# ==========================================
# 3. 注册表：动态路由 (Dispatcher)
# ==========================================
# 以后新增任何数据类型，只需要加在这个字典里
COOKER_REGISTRY = {
    "text": TextCooker(),
    "message": MessageCooker(),
    "sft_text": SftTextCooker(),
    "sft_image_und": SftImageUndCooker(),
    "generation": GenerationCooker(),
    "understanding": UnderstandingCooker(),
    "editing": EditingCooker(),
    "interleaved": InterleavedCooker(),
    # "detection": DetectionCooker(),  # 未来随时扩展
    # "llava_format": LlavaFormatCooker(), # 甚至可以按数据集格式分类
}


def cook_multimodal_sample(
    sample: dict, gen_max_native_pixels: int = None
) -> "RawMultimodalSample":
    """
    统一的数据清洗入口 (Dispatcher)。
    不再包含臃肿的 if-else，只负责将数据路由给对应的 Cooker。
    """
    # 兼容 data_id 含 '.' 导致 Energon 把 ext 切成 'xxx.task_type' 的情况：
    # 把所有以标准字段名结尾的 key 提取并合并到 sample 顶层
    # 部分数据data id格式有问题，补救代码
    for std_field in ("task_type", "json", "jpgs"):
        if std_field not in sample:
            for k in list(sample.keys()):
                if isinstance(k, str) and k.endswith("." + std_field):
                    sample[std_field] = sample[k]
                    break

    raw_tt = sample.get("task_type", None)
    task_type = raw_tt if raw_tt is not None else "understanding"
    # task_type 为纯文本 (UTF-8)；兼容旧数据的 pickle 编码
    task_type = decode_task_type(task_type, tuple(COOKER_REGISTRY))
    if task_type == '["generation"]':
        task_type = "generation"
    cooker = COOKER_REGISTRY.get(task_type)
    if not cooker:
        raise ValueError(f"Unsupported task_type: '{task_type}'. Please register a new Cooker.")

    if task_type == "generation":
        return cooker.cook(sample, max_native_pixels=gen_max_native_pixels)
    return cooker.cook(sample)
