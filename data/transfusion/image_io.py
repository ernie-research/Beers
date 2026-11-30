"""Local image loading for the Transfusion data pipeline.

Training samples reference their images in one of three ways:

1. **Local paths** (recommended).  The ``jpgs`` member of a WebDataset sample is
   a JSON list of file paths.  Absolute paths are used as-is.  Relative paths
   are resolved against, in order of priority:

   * ``subflavors.image_root`` of the dataset entry in the Metadataset YAML,
   * the ``CHEERS_IMAGE_ROOT`` environment variable,
   * the current working directory.

2. **Embedded bytes**.  The encoded image files are stored inside the shard as
   members ``<key>.img0``, ``<key>.img1``, ... (see
   ``tools/build_energon_dataset.py --embed-images``).

3. **Decoded arrays** (legacy).  ``jpgs`` is a pickled list of ``numpy`` arrays.

Remote object-storage URLs are intentionally not supported: download the
images first and reference them by local path.

Environment variables:
    CHEERS_IMAGE_ROOT                 Default root for relative image paths.
    CHEERS_IMAGE_READ_MAX_ATTEMPTS    Read attempts per image (default: 2).
    CHEERS_MAX_SOURCE_IMAGE_PIXELS    Skip source images above this pixel count
                                      (default: 64 * 1024 * 1024).
"""

import io
import json
import logging
import math
import os
import pickle
import re
import time
from typing import Any, List, Optional, Sequence, Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

IMAGE_ROOT_ENV = "CHEERS_IMAGE_ROOT"

_IMAGE_READ_MAX_ATTEMPTS = 2
_IMAGE_READ_RETRY_DELAY_SECONDS = 0.2
_MAX_SOURCE_IMAGE_PIXELS = 64 * 1024 * 1024

_URL_SCHEME = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*)://")
_EMBEDDED_IMAGE_KEY = re.compile(r"^img(\d+)$")

ImageSource = Union[str, bytes, np.ndarray]


def _read_positive_int_env(name: str, default: int) -> int:
    """Read a positive integer from the environment without breaking startup."""
    value = os.getenv(name)
    if value is None:
        return default
    try:
        value = int(value)
    except (TypeError, ValueError):
        logger.warning("Invalid %s=%r; using default %d", name, value, default)
        return default
    if value <= 0:
        logger.warning("Invalid %s=%r; using default %d", name, value, default)
        return default
    return value


_IMAGE_READ_MAX_ATTEMPTS = _read_positive_int_env(
    "CHEERS_IMAGE_READ_MAX_ATTEMPTS", _IMAGE_READ_MAX_ATTEMPTS
)
_MAX_SOURCE_IMAGE_PIXELS = _read_positive_int_env(
    "CHEERS_MAX_SOURCE_IMAGE_PIXELS", _MAX_SOURCE_IMAGE_PIXELS
)


class RemoteImageError(ValueError):
    """Raised when a sample references an image by a remote URL."""


def source_image_pixel_limit(max_pixels: Optional[int] = None) -> int:
    """Return the effective source-image safety limit.

    ``_MAX_SOURCE_IMAGE_PIXELS`` is a process-wide safety cap.  A task-specific
    limit (currently generation only) may make the cap stricter, but must not
    weaken the global protection.
    """
    if max_pixels is None:
        return _MAX_SOURCE_IMAGE_PIXELS
    return min(_MAX_SOURCE_IMAGE_PIXELS, int(max_pixels))


def source_image_is_too_large(
    width: int, height: int, max_pixels: Optional[int] = None
) -> bool:
    return (
        width <= 0
        or height <= 0
        or width * height > source_image_pixel_limit(max_pixels)
    )


# ---------------------------------------------------------------------------
# Decoding the ``jpgs`` / ``task_type`` members
# ---------------------------------------------------------------------------
class _RestrictedUnpickler(pickle.Unpickler):
    """Unpickler for legacy shards that only reconstructs plain data.

    Legacy shards store ``jpgs`` / ``task_type`` with ``pickle``.  Unpickling
    arbitrary data can execute code, so only the globals needed to rebuild
    ``list`` / ``str`` / ``bytes`` / ``numpy.ndarray`` payloads are allowed.
    """

    _ALLOWED = {
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy._core.multiarray", "scalar"),
        ("_codecs", "encode"),
    }

    def find_class(self, module, name):
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(
            f"Refusing to unpickle {module}.{name}: dataset members may only "
            "contain lists of paths, bytes or numpy arrays"
        )


def restricted_pickle_loads(payload: bytes) -> Any:
    return _RestrictedUnpickler(io.BytesIO(payload)).load()


def decode_task_type(raw: Any, known_types: Sequence[str] = ()) -> Any:
    """Decode the ``task_type`` member (plain UTF-8 text or legacy pickle)."""
    if not isinstance(raw, (bytes, bytearray)):
        return raw
    raw = bytes(raw)
    try:
        text = raw.decode("utf-8").strip()
    except UnicodeDecodeError:
        text = None
    if text is not None and (not known_types or text in known_types):
        return text
    try:
        return restricted_pickle_loads(raw)
    except Exception:
        if text is not None:
            return text
        raise


def decode_image_list(raw: Any) -> Optional[list]:
    """Decode the ``jpgs`` member into a list of image sources.

    Accepts an already-decoded list, a JSON list of paths (preferred), or a
    legacy pickled list.  Returns ``None`` when there are no images.
    """
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw)
        if not raw:
            return None
        if raw.lstrip()[:1] == b"[":
            try:
                raw = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raw = restricted_pickle_loads(raw)
        else:
            raw = restricted_pickle_loads(raw)
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, tuple):
        raw = list(raw)
    if not isinstance(raw, list):
        raise ValueError(f"Unsupported image list type: {type(raw).__name__}")
    return raw or None


def collect_image_sources(sample: dict) -> Optional[list]:
    """Return the ordered image sources of one crude sample, or ``None``.

    ``jpgs`` takes priority; otherwise embedded members ``img0``, ``img1``, ...
    are used in numeric order.
    """
    sources = decode_image_list(sample.get("jpgs"))
    if sources:
        return sources
    embedded = []
    for key, value in sample.items():
        if not isinstance(key, str):
            continue
        match = _EMBEDDED_IMAGE_KEY.match(key)
        if match and isinstance(value, (bytes, bytearray)):
            embedded.append((int(match.group(1)), bytes(value)))
    if not embedded:
        return None
    embedded.sort(key=lambda item: item[0])
    return [payload for _, payload in embedded]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def resolve_image_path(reference: str, image_root: Optional[str] = None) -> str:
    """Map an image reference stored in a sample to a local filesystem path."""
    match = _URL_SCHEME.match(reference)
    if match:
        scheme = match.group(1).lower()
        if scheme != "file":
            raise RemoteImageError(
                f"Remote image URL is not supported: {reference!r}. Download the "
                "images and rebuild the dataset with local paths "
                "(see tools/build_energon_dataset.py)."
            )
        reference = reference[len(match.group(0)):]
    reference = os.path.expanduser(reference)
    if os.path.isabs(reference):
        return reference
    root = image_root or os.getenv(IMAGE_ROOT_ENV)
    if root:
        return os.path.join(os.path.expanduser(root), reference)
    return reference


def _read_bytes(source: ImageSource, image_root: Optional[str]) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    with open(resolve_image_path(source, image_root), "rb") as stream:
        return stream.read()


def _describe(source: ImageSource) -> str:
    if isinstance(source, str):
        return source
    return f"<embedded {len(source)} bytes>"


def _decode_svg(data: bytes, max_pixels: Optional[int], description: str):
    """Rasterize an SVG with PyMuPDF (optional dependency)."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        logger.warning(
            "Skipping SVG image %s: install PyMuPDF to enable SVG support",
            description,
        )
        return None

    doc = fitz.open(stream=data, filetype="svg")
    try:
        page = doc.load_page(0)
        estimated_width = math.ceil(page.rect.width * 300 / 72)
        estimated_height = math.ceil(page.rect.height * 300 / 72)
        if source_image_is_too_large(estimated_width, estimated_height, max_pixels):
            logger.warning(
                "Skipping oversized SVG image %s, estimated_size=%dx%d, "
                "limit_pixels=%d",
                description,
                estimated_width,
                estimated_height,
                source_image_pixel_limit(max_pixels),
            )
            return None
        pix = page.get_pixmap(dpi=300, alpha=False)
        if source_image_is_too_large(pix.width, pix.height, max_pixels):
            logger.warning(
                "Skipping oversized SVG image %s, size=%dx%d, limit_pixels=%d",
                description,
                pix.width,
                pix.height,
                source_image_pixel_limit(max_pixels),
            )
            return None
        return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    finally:
        doc.close()


def _decode_image(data: bytes, max_pixels: Optional[int], description: str):
    """Decode encoded image bytes to an RGB ``PIL.Image`` (``None`` = skip)."""
    head = data[:256].lstrip()
    if head[:4] == b"<svg" or head[:5] == b"<?xml":
        return _decode_svg(data, max_pixels, description)

    with Image.open(io.BytesIO(data)) as source_image:
        width, height = source_image.size
        if source_image_is_too_large(width, height, max_pixels):
            logger.warning(
                "Skipping oversized image %s, size=%dx%d, limit_pixels=%d",
                description,
                width,
                height,
                source_image_pixel_limit(max_pixels),
            )
            return None
        return source_image.convert("RGB")


def load_images(
    sources: Sequence[ImageSource],
    max_pixels: Optional[int] = None,
    image_root: Optional[str] = None,
) -> Optional[List[Image.Image]]:
    """Load every image of one sample from local storage.

    Args:
        sources: Local paths and/or encoded image bytes, in sample order.
        max_pixels: Optional task-specific source pixel limit.  The effective
            limit is never higher than the global safety cap.
        image_root: Root directory for relative paths (overrides
            ``CHEERS_IMAGE_ROOT``).

    Returns:
        The decoded RGB images, or ``None`` when any image is unreadable or
        oversized.  A partial list is never returned: callers skip the whole
        sample, preserving the alignment between image tokens and payloads.

    Raises:
        RemoteImageError: a source is a remote URL (a dataset-level
            misconfiguration that should fail loudly rather than be skipped).
    """
    images = []
    for image_index, source in enumerate(sources):
        if not isinstance(source, (str, bytes, bytearray)):
            logger.warning(
                "Skipping sample: image index=%d has unsupported type %s",
                image_index,
                type(source).__name__,
            )
            return None

        last_error = None
        image = None
        for attempt in range(_IMAGE_READ_MAX_ATTEMPTS):
            try:
                data = _read_bytes(source, image_root)
                image = _decode_image(data, max_pixels, _describe(source))
                last_error = None
                break
            except RemoteImageError:
                raise
            except FileNotFoundError as error:
                # A missing file will not appear on retry.
                last_error = error
                break
            except Exception as error:  # transient I/O or a corrupt file
                last_error = error
                if attempt + 1 < _IMAGE_READ_MAX_ATTEMPTS:
                    time.sleep(_IMAGE_READ_RETRY_DELAY_SECONDS * (2**attempt))

        if last_error is not None:
            summary = (str(last_error).splitlines() or [""])[0]
            logger.warning(
                "Skipping sample: cannot load image index=%d, source=%s, "
                "error=%s: %s",
                image_index,
                _describe(source),
                type(last_error).__name__,
                summary,
            )
            return None
        if image is None:
            return None
        images.append(image)
    return images
