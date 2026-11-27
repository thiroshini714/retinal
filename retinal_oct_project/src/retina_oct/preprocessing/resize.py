"""Deterministic resizing shared by the cache builder, training and the app (one source of truth)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def to_grayscale_square(image: Image.Image, size: int, mode: str = "squash") -> np.ndarray:
    """Convert to 8-bit grayscale and resize to ``size x size``.

    ``squash`` resizes directly (aspect ratio changes); ``pad`` letterboxes with black so the
    aspect ratio is kept. OCT B-scans are grayscale, so a single channel loses no information.
    """
    gray = image.convert("L")
    if mode == "squash":
        resized = gray.resize((size, size), Image.BILINEAR)
    elif mode == "pad":
        scale = size / max(gray.width, gray.height)
        new_w, new_h = max(1, round(gray.width * scale)), max(1, round(gray.height * scale))
        inner = gray.resize((new_w, new_h), Image.BILINEAR)
        resized = Image.new("L", (size, size), 0)
        resized.paste(inner, ((size - new_w) // 2, (size - new_h) // 2))
    else:
        raise ValueError(f"Unknown resize mode {mode!r}; use 'squash' or 'pad'")
    return np.asarray(resized, dtype=np.uint8)
