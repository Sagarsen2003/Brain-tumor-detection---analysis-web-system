"""Shared image handling for training and the local demo."""
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
LABELS = ("Glioma", "Meningioma", "Pituitary", "No tumor")
SIZE = 128
MAX_BYTES = 8 * 1024 * 1024


def decode(raw):
    """Read one 2D slice, honoring EXIF orientation and dropping metadata."""
    if len(raw) > MAX_BYTES:
        raise ValueError("Choose an image smaller than 8 MB.")
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG")) as source:
            if source.width * source.height > 12_000_000 or min(source.size) < 64:
                raise ValueError("Use an image at least 64 pixels per side and up to 12 megapixels.")
            if getattr(source, "is_animated", False):
                raise ValueError("Choose a single MRI slice.")
            image = ImageOps.exif_transpose(source).convert("L")
            image.info.clear()
            return image
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("Could not read this image. Choose a valid JPG or PNG.") from exc


def pixels(image):
    return np.asarray(image.resize((SIZE, SIZE), Image.Resampling.BILINEAR), dtype=np.uint8)


def normalized(batch):
    return batch.astype(np.float32)[:, None] / 127.5 - 1.0
