"""Load the exported model and predict on a single uploaded image (used by the Streamlit app).

The predictor applies exactly the evaluation preprocessing used during training, as recorded in
``model_card.json``. It never returns a hard-coded or placeholder prediction.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from ..config import load_json
from ..preprocessing.resize import to_grayscale_square

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_BYTES = 20 * 1024 * 1024
MIN_SIDE = 64


class InvalidImageError(ValueError):
    """The uploaded file cannot be used for prediction; the message is safe to show to users."""


@dataclass
class ValidatedImage:
    image: Image.Image
    warnings: list[str]


def validate_upload(data: bytes, filename: str) -> ValidatedImage:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError(f"Unsupported file type '{ext or 'none'}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.")
    if not data:
        raise InvalidImageError("The file is empty.")
    if len(data) > MAX_BYTES:
        raise InvalidImageError(f"The file is larger than {MAX_BYTES // 2**20} MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidImageError(f"The file could not be read as an image ({type(exc).__name__}).") from exc
    if min(image.size) < MIN_SIDE:
        raise InvalidImageError(f"The image is too small ({image.width}x{image.height}); minimum side is {MIN_SIDE}px.")
    warnings = []
    if image.mode in ("RGB", "RGBA"):
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
        spread = np.abs(rgb - rgb.mean(axis=2, keepdims=True)).mean()
        if spread > 8:  # OCT B-scans are grayscale; strong colour suggests a different kind of image
            warnings.append("This image contains colour. OCT B-scans are grayscale, so it may not be an OCT scan "
                            "and the prediction may be meaningless.")
    return ValidatedImage(image=image, warnings=warnings)


class Predictor:
    def __init__(self, model_dir: str | Path, device: str | None = None):
        import torch

        from ..models.factory import build_model, gradcam_layer, input_channels
        from ..preprocessing.transforms import build_transforms

        model_dir = Path(model_dir)
        card_path, weights_path = model_dir / "model_card.json", model_dir / "best_model.pt"
        if not card_path.exists() or not weights_path.exists():
            raise FileNotFoundError(f"Expected model_card.json and best_model.pt in {model_dir}. "
                                    "Run the export stage (main.py export) and copy the folder here.")
        self.card: dict[str, Any] = load_json(card_path)
        self.class_names: list[str] = self.card["class_names"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        params = self.card["params"]
        self.model = build_model(params, len(self.class_names), pretrained=False)
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.in_channels = input_channels(params)
        self.layer_path = gradcam_layer(params)
        pre = self.card["preprocessing"]
        self.image_size, self.resize_mode = int(pre["image_size"]), pre["resize_mode"]
        self.train_stats = pre["train_pixel_stats"]
        self.transform = build_transforms(self.in_channels, self.train_stats, None, train=False)
        self._torch = torch

    def preprocess(self, image: Image.Image):
        array = to_grayscale_square(image, self.image_size, self.resize_mode)
        return self.transform(array).unsqueeze(0).to(self.device), array

    def predict(self, image: Image.Image) -> dict[str, Any]:
        tensor, _ = self.preprocess(image)
        with self._torch.no_grad():
            probs = self._torch.softmax(self.model(tensor), dim=1)[0].cpu().numpy()
        order = np.argsort(probs)[::-1]
        return {"label": self.class_names[order[0]], "confidence": float(probs[order[0]]),
                "probabilities": {self.class_names[i]: float(probs[i]) for i in range(len(probs))}}

    def gradcam(self, image: Image.Image, target: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return (resized grayscale [0,1], heatmap [0,1]) for the predicted or given class."""
        import copy

        from ..explainability.gradcam import GradCAM

        tensor, array = self.preprocess(image)
        cam = GradCAM(copy.deepcopy(self.model), self.layer_path)
        try:
            heat, _ = cam(tensor, None if target is None else self.class_names.index(target))
        finally:
            cam.remove()
        return array / 255.0, heat
