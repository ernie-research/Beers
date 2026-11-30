#!/usr/bin/env python3
"""Build a Megatron-Energon WebDataset from local JSONL annotations and images.

The output directory can be referenced directly from a Metadataset YAML
(``recipe/transfusion/probs/*.example.yaml``).  It contains::

    shard_000000.tar        WebDataset shard
    shard_000000.tar.idx    Energon sample index
    .nv-meta/               Energon metadata (CrudeWebdataset)

Every sample consists of the members::

    <key>.task_type   task name (UTF-8 text)
    <key>.json        {"text": [...], "mask": [...]}  (or the raw SFT message)
    <key>.jpgs        JSON list of image paths              (default)
    <key>.img0 ...    encoded image files                   (--embed-images)

``text`` is a list of fragments; the fragment ``"<image>"`` is a placeholder
for the next image.  ``mask`` has one 0/1 entry per fragment: ``1`` marks what
the model must produce (assistant text / generated image), ``0`` marks the
given context (user text / input image).

Input JSONL: one JSON object per line, in any of these forms.

1. Text-to-image (``--task-type generation``)::

       {"image": "cats/001.jpg", "caption": "a cat on a sofa"}
       {"image": "cats/001.jpg", "captions": ["short caption", "long caption"]}

2. Image editing (``--task-type editing``)::

       {"source_images": ["in.jpg"], "instruction": "make it night",
        "target_image": "out.jpg"}

3. Image understanding (``--task-type understanding``)::

       {"images": ["doc.png"],
        "conversations": [{"role": "user", "content": "<image>\\nWhat is this?"},
                          {"role": "assistant", "content": "An invoice."}]}

4. Explicit fragments (any task type, including ``interleaved`` / ``text`` /
   ``message``)::

       {"task_type": "understanding", "images": ["a.jpg"],
        "text": ["<image>", "Describe the image.", "A dog."], "mask": [0, 0, 1]}

5. Raw SFT messages (``sft_text`` / ``sft_image_und``)::

       {"task_type": "sft_image_und", "images": ["a.jpg"],
        "json": {"prompt": [...], "candidates": [[...]]}}

Optional field for every form: ``id`` (sample key).

Image paths are stored exactly as written in the JSONL.  Relative paths are
resolved at training time against ``subflavors.image_root`` of the dataset
entry or the ``CHEERS_IMAGE_ROOT`` environment variable, so a dataset stays
valid when the image folder is moved.  Use ``--absolute-paths`` to store
absolute paths, or ``--embed-images`` for a self-contained dataset.

Example::

    python tools/build_energon_dataset.py \\
        --input annotations.jsonl --image-root /data/my_images \\
        --task-type generation --output-dir datasets/my_t2i
"""

import argparse
import io
import json
import logging
import os
import re
import struct
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("build_energon_dataset")

IMAGE_PLACEHOLDER = "<image>"
TASK_TYPES = (
    "generation",
    "editing",
    "understanding",
    "interleaved",
    "text",
    "message",
    "sft_text",
    "sft_image_und",
)
_KEY_SANITIZER = re.compile(r"[^A-Za-z0-9_\-]")
_URL_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")


class RecordError(ValueError):
    """A JSONL record that cannot be converted."""


# ---------------------------------------------------------------------------
# Record -> sample
# ---------------------------------------------------------------------------
def _as_list(value: Any, field: str) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise RecordError(f"'{field}' must be a string or a list of strings")


def _check_fragments(text: Any, mask: Any) -> Tuple[List[str], List[int]]:
    if not isinstance(text, list) or not text:
        raise RecordError("'text' must be a non-empty list of fragments")
    if any(not isinstance(fragment, str) for fragment in text):
        raise RecordError("every 'text' fragment must be a string")
    if not isinstance(mask, list) or len(mask) != len(text):
        raise RecordError("'mask' must be a list with one entry per text fragment")
    if any(isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1) for v in mask):
        raise RecordError("'mask' entries must be the integers 0 or 1")
    return text, mask


def _from_generation(record: dict) -> Tuple[dict, List[str]]:
    image = record.get("image")
    if not isinstance(image, str) or not image:
        raise RecordError("generation record needs an 'image' path")
    captions = _as_list(record.get("captions", record.get("caption")), "caption")
    captions = [caption.strip() for caption in captions if caption.strip()]
    if not captions:
        raise RecordError("generation record needs a non-empty 'caption'")
    if len(captions) == 1:
        payload = {"text": [captions[0], IMAGE_PLACEHOLDER], "mask": [0, 1]}
    else:
        # Multi-caption form: the data loader draws one caption at random
        # every time the sample is read.
        payload = {"text": captions, "mask": [0, 1]}
    return payload, [image]


def _from_editing(record: dict) -> Tuple[dict, List[str]]:
    sources = _as_list(
        record.get("source_images", record.get("source_image")), "source_images"
    )
    target = record.get("target_image")
    instruction = record.get("instruction")
    if not sources:
        raise RecordError("editing record needs 'source_images'")
    if not isinstance(target, str) or not target:
        raise RecordError("editing record needs a 'target_image' path")
    if not isinstance(instruction, str) or not instruction.strip():
        raise RecordError("editing record needs a non-empty 'instruction'")
    text = [IMAGE_PLACEHOLDER] * len(sources) + [instruction.strip(), IMAGE_PLACEHOLDER]
    mask = [0] * (len(sources) + 1) + [1]
    return {"text": text, "mask": mask}, sources + [target]


def _from_conversations(record: dict) -> Tuple[dict, List[str]]:
    images = _as_list(record.get("images", record.get("image")), "images")
    conversations = record.get("conversations")
    if not isinstance(conversations, list) or not conversations:
        raise RecordError("understanding record needs 'conversations'")
    text: List[str] = []
    mask: List[int] = []
    for turn in conversations:
        if not isinstance(turn, dict):
            raise RecordError("every conversation turn must be an object")
        role = turn.get("role", turn.get("from"))
        content = turn.get("content", turn.get("value"))
        if role in ("user", "human"):
            flag = 0
        elif role in ("assistant", "gpt"):
            flag = 1
        else:
            raise RecordError(f"unknown conversation role {role!r}")
        if not isinstance(content, str):
            raise RecordError("conversation content must be a string")
        pieces = content.split(IMAGE_PLACEHOLDER)
        for index, piece in enumerate(pieces):
            if index > 0:
                if flag == 1:
                    raise RecordError("'<image>' is only allowed in user turns")
                text.append(IMAGE_PLACEHOLDER)
                mask.append(0)
            piece = piece.strip()
            if piece:
                text.append(piece)
                mask.append(flag)
    placeholders = text.count(IMAGE_PLACEHOLDER)
    if images and placeholders == 0:
        # No explicit placeholder: put all images in front of the first turn.
        text = [IMAGE_PLACEHOLDER] * len(images) + text
        mask = [0] * len(images) + mask
    return {"text": text, "mask": mask}, images


def convert_record(record: dict, default_task_type: Optional[str]) -> Tuple[str, dict, List[str]]:
    """Return ``(task_type, json_payload, image_paths)`` for one JSONL record."""
    if not isinstance(record, dict):
        raise RecordError("record must be a JSON object")
    task_type = record.get("task_type", default_task_type)
    if task_type not in TASK_TYPES:
        raise RecordError(
            f"unknown task_type {task_type!r}; pass --task-type or add a "
            f"'task_type' field (one of {', '.join(TASK_TYPES)})"
        )

    if task_type in ("sft_text", "sft_image_und"):
        payload = record.get("json")
        if not isinstance(payload, dict) or not payload.get("prompt") or not payload.get("candidates"):
            raise RecordError(f"{task_type} record needs 'json' with 'prompt' and 'candidates'")
        images = _as_list(record.get("images"), "images")
        if task_type == "sft_text" and images:
            raise RecordError("sft_text records cannot carry images")
        return task_type, payload, images

    if "text" in record and "mask" in record:
        text, mask = _check_fragments(record["text"], record["mask"])
        payload, images = {"text": text, "mask": mask}, _as_list(record.get("images"), "images")
    elif task_type == "text":
        text = _as_list(record.get("text"), "text")
        if not any(fragment.strip() for fragment in text):
            raise RecordError("text record needs non-empty 'text'")
        payload, images = {"text": text, "mask": [1] * len(text)}, []
    elif task_type == "message":
        prompt, answer = record.get("input"), record.get("output")
        if not isinstance(prompt, str) or not isinstance(answer, str) or not (prompt or answer):
            raise RecordError("message record needs string 'input' and 'output'")
        payload, images = {"text": [prompt, answer], "mask": [0, 1]}, []
    elif task_type == "generation":
        payload, images = _from_generation(record)
    elif task_type == "editing":
        payload, images = _from_editing(record)
    elif task_type == "understanding":
        payload, images = _from_conversations(record)
    else:
        raise RecordError(f"{task_type} records need explicit 'text' and 'mask' fields")

    text, mask = payload["text"], payload["mask"]
    multi_caption = (
        task_type == "generation" and IMAGE_PLACEHOLDER not in text and mask == [0, 1]
    )
    if not multi_caption:
        _check_fragments(text, mask)
        placeholders = text.count(IMAGE_PLACEHOLDER)
        if placeholders != len(images):
            raise RecordError(
                f"{placeholders} '<image>' placeholder(s) but {len(images)} image(s)"
            )
        if task_type in ("generation", "editing", "interleaved") and not any(
            fragment == IMAGE_PLACEHOLDER and flag == 1 for fragment, flag in zip(text, mask)
        ):
            raise RecordError(f"{task_type} record has no '<image>' fragment with mask=1")
        if task_type == "understanding" and not any(
            flag == 1 and fragment and fragment != IMAGE_PLACEHOLDER
            for fragment, flag in zip(text, mask)
        ):
            raise RecordError("understanding record has no text fragment with mask=1")
    elif len(images) != 1:
        raise RecordError("multi-caption generation record needs exactly one image")
    if task_type in ("text", "message") and images:
        raise RecordError(f"{task_type} records cannot carry images")

    return task_type, payload, images


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def local_image_path(reference: str, image_root: Optional[str]) -> str:
    if _URL_SCHEME.match(reference):
        if not reference.startswith("file://"):
            raise RecordError(
                f"remote image URL {reference!r} is not supported; download it first"
            )
        reference = reference[len("file://"):]
    reference = os.path.expanduser(reference)
    if os.path.isabs(reference) or not image_root:
        return reference
    return os.path.join(image_root, reference)


def check_image(path: str, decode: bool) -> None:
    if not os.path.isfile(path):
        raise RecordError(f"image not found: {path}")
    if decode:
        from PIL import Image

        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as error:  # noqa: BLE001 - report any decoder failure
            raise RecordError(f"cannot decode image {path}: {error}") from error


# ---------------------------------------------------------------------------
# Energon WebDataset writer
# ---------------------------------------------------------------------------
def _add_member(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def create_tar_index(tar_path: Path) -> int:
    """Write the Energon ``.tar.idx`` file and return the number of samples.

    The index is a sequence of unsigned 64-bit integers: the byte offset of
    the first member of every sample, followed by the total size as sentinel.
    """
    sample_count = 0
    with open(tar_path, "rb") as f_in, open(f"{tar_path}.idx", "wb") as f_out:
        tar = tarfile.open(fileobj=f_in, mode="r|")
        last_key = None
        for member in tar:
            if not member.isfile() or member.name.startswith(("__", ".")):
                continue
            # WebDataset convention: the sample key ends at the first dot.
            key = member.name.split(".", 1)[0]
            if key != last_key:
                f_out.write(struct.pack("Q", member.offset))
                last_key = key
                sample_count += 1
        f_out.write(struct.pack("Q", f_in.tell()))
    return sample_count


def write_nv_meta(output_dir: Path, shard_counts: Dict[str, int]) -> None:
    meta = output_dir / ".nv-meta"
    meta.mkdir(exist_ok=True)
    (meta / ".info.yaml").write_text(
        "shard_counts:\n" + "".join(f"  {name}: {count}\n" for name, count in shard_counts.items())
    )
    (meta / "split.yaml").write_text(
        "split_parts:\n  train:\n"
        + "".join(f"    - {name}\n" for name in shard_counts)
        + "  val: []\n  test: []\n"
    )
    (meta / "dataset.yaml").write_text(
        "__module__: megatron.energon\n__class__: CrudeWebdataset\n"
    )


class ShardWriter:
    def __init__(self, output_dir: Path, samples_per_shard: int):
        self.output_dir = output_dir
        self.samples_per_shard = samples_per_shard
        self.shard_counts: Dict[str, int] = {}
        self._tar: Optional[tarfile.TarFile] = None
        self._name: Optional[str] = None
        self._keys = set()

    def _roll(self) -> None:
        self.close()
        self._name = f"shard_{len(self.shard_counts):06d}.tar"
        self.shard_counts[self._name] = 0
        self._keys = set()  # keys only need to be unique within a shard
        self._tar = tarfile.open(self.output_dir / self._name, "w")

    def unique_key(self, raw: str) -> str:
        if self._tar is None or self.shard_counts[self._name] >= self.samples_per_shard:
            self._roll()
        key = _KEY_SANITIZER.sub("_", raw) or "sample"
        candidate, suffix = key, 1
        while candidate in self._keys:
            candidate = f"{key}_{suffix}"
            suffix += 1
        self._keys.add(candidate)
        return candidate

    def write(self, key: str, members: Dict[str, bytes]) -> None:
        if self._tar is None or self.shard_counts[self._name] >= self.samples_per_shard:
            self._roll()
        for extension, payload in members.items():
            _add_member(self._tar, f"{key}.{extension}", payload)
        self.shard_counts[self._name] += 1

    def close(self) -> None:
        if self._tar is not None:
            self._tar.close()
            self._tar = None
            written = create_tar_index(self.output_dir / self._name)
            if written != self.shard_counts[self._name]:
                raise RuntimeError(
                    f"index mismatch for {self._name}: indexed {written}, "
                    f"wrote {self.shard_counts[self._name]}"
                )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", nargs="+", required=True, help="Input JSONL file(s)")
    parser.add_argument("--output-dir", required=True, help="Output dataset directory (must be empty)")
    parser.add_argument(
        "--task-type", choices=TASK_TYPES, default=None,
        help="Task type for records without a 'task_type' field",
    )
    parser.add_argument(
        "--image-root", default=None,
        help="Directory that relative image paths in the JSONL refer to",
    )
    parser.add_argument(
        "--absolute-paths", action="store_true",
        help="Store absolute image paths instead of the paths written in the JSONL",
    )
    parser.add_argument(
        "--embed-images", action="store_true",
        help="Store the encoded image files inside the shards (self-contained dataset)",
    )
    parser.add_argument(
        "--skip-image-check", action="store_true",
        help="Do not verify that every referenced image file exists",
    )
    parser.add_argument(
        "--verify-images", action="store_true",
        help="Additionally decode every image header with Pillow (slower)",
    )
    parser.add_argument("--samples-per-shard", type=int, default=10000)
    parser.add_argument(
        "--max-errors", type=int, default=20,
        help="Number of rejected records to report in detail",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    if args.samples_per_shard <= 0:
        sys.exit("--samples-per-shard must be positive")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.glob("*.tar")) or (output_dir / ".nv-meta").exists():
        sys.exit(f"{output_dir} already contains a dataset; use an empty directory")
    image_root = os.path.abspath(os.path.expanduser(args.image_root)) if args.image_root else None

    stats: Counter = Counter()
    reported = 0
    writer = ShardWriter(output_dir, args.samples_per_shard)
    try:
        for input_index, input_path in enumerate(args.input):
            stem = f"{input_index:03d}_{Path(input_path).stem}"
            with open(input_path, "r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    stats["records"] += 1
                    try:
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError as error:
                            raise RecordError(f"invalid JSON: {error}") from error
                        task_type, payload, images = convert_record(record, args.task_type)
                        local_paths = [local_image_path(image, image_root) for image in images]
                        if not args.skip_image_check or args.embed_images:
                            for path in local_paths:
                                check_image(path, decode=args.verify_images)
                    except RecordError as error:
                        stats["rejected"] += 1
                        if reported < args.max_errors:
                            reported += 1
                            log.warning("%s:%d rejected: %s", input_path, line_number, error)
                        continue

                    raw_key = record.get("id", record.get("data_id"))
                    key = writer.unique_key(
                        str(raw_key) if raw_key not in (None, "") else f"{stem}_{line_number:09d}"
                    )
                    members = {
                        "task_type": task_type.encode("utf-8"),
                        "json": json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    }
                    if images and args.embed_images:
                        for index, path in enumerate(local_paths):
                            with open(path, "rb") as image_stream:
                                members[f"img{index}"] = image_stream.read()
                    elif images:
                        stored = (
                            [os.path.abspath(path) for path in local_paths]
                            if args.absolute_paths
                            else images
                        )
                        members["jpgs"] = json.dumps(stored, ensure_ascii=False).encode("utf-8")
                    writer.write(key, members)
                    stats["written"] += 1
                    stats[f"written[{task_type}]"] += 1
    finally:
        writer.close()

    if not stats["written"]:
        sys.exit("No valid samples were written; see the warnings above")
    write_nv_meta(output_dir, writer.shard_counts)

    log.info("records=%d written=%d rejected=%d", stats["records"], stats["written"], stats["rejected"])
    for name, count in sorted(stats.items()):
        if name.startswith("written["):
            log.info("  %s: %d", name[len("written["):-1], count)
    log.info("%d shard(s) written to %s", len(writer.shard_counts), output_dir)
    if image_root and not args.embed_images and not args.absolute_paths:
        log.info(
            "Relative image paths were stored; set 'subflavors: {image_root: %s}' on the "
            "dataset entry of your Metadataset YAML (or export CHEERS_IMAGE_ROOT).",
            image_root,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
