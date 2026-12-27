"""Match the original notebook's center-fit Lanczos preprocessing."""
from PIL import Image, ImageOps
import numpy as np
from .config import IMAGE_SIZE


def preprocess(image: Image.Image) -> np.ndarray:
    fitted = ImageOps.fit(image.convert("RGB"), (IMAGE_SIZE, IMAGE_SIZE),
                          method=Image.Resampling.LANCZOS)
    return np.asarray(fitted, dtype=np.float32) / np.float32(255.0)
