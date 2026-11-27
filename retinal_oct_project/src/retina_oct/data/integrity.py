"""Image readability, format and duplicate checks on the original image bytes."""

from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError


def inspect_image_bytes(data: bytes | None) -> tuple[dict[str, Any], Image.Image | None]:
    """Fully decode one image and describe it.

    Returns ``(info, image)``; ``image`` is None when unreadable. ``info`` always contains
    ``readable`` and, when unreadable, ``error`` with the exact exception text.
    """
    info: dict[str, Any] = {
        "readable": False, "error": None, "format": None, "width": None, "height": None,
        "mode": None, "num_bytes": None, "md5": None, "pixel_md5": None,
    }
    if not data:
        info["error"] = "empty or missing image bytes"
        return info, None
    info["num_bytes"] = len(data)
    info["md5"] = hashlib.md5(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()  # structural check
        image = Image.open(io.BytesIO(data))
        image.load()  # full pixel decode: catches truncated files verify() misses
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info, None
    info.update(
        readable=True, format=image.format, width=image.width, height=image.height, mode=image.mode,
        pixel_md5=hashlib.md5(np.asarray(image).tobytes()).hexdigest(),
    )
    return info, image


def duplicate_summary(manifest, hash_column: str = "md5") -> dict[str, Any]:
    """Count exact duplicates (identical bytes or pixels), within and across splits and labels."""
    readable = manifest[manifest["readable"]]
    groups = readable.groupby(hash_column)
    sizes = groups.size()
    dup_hashes = sizes[sizes > 1].index
    dups = readable[readable[hash_column].isin(dup_hashes)]
    cross_split = dups.groupby(hash_column)["original_split"].nunique()
    cross_label = dups.groupby(hash_column)["label"].nunique()
    return {
        "hash": hash_column,
        "duplicate_groups": int(len(dup_hashes)),
        "images_in_duplicate_groups": int(len(dups)),
        "redundant_copies": int(len(dups) - len(dup_hashes)),
        "groups_spanning_original_splits": int((cross_split > 1).sum()),
        "groups_with_conflicting_labels": int((cross_label > 1).sum()),
        "note": "Exact matches only; near-duplicates (re-encoded or cropped copies) are not detected.",
    }
