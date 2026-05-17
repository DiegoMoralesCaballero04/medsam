"""Utilidades de imagen para MedSAM: lectura, normalización y resize."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


TARGET_SIZE = 1024  # MedSAM trabaja con imágenes 1024x1024


def load_image_rgb(path: Path) -> np.ndarray:
    """Carga una imagen como array RGB uint8."""
    img = Image.open(path).convert("RGB")
    return np.array(img)


def resize_long_side(img: np.ndarray, target: int = TARGET_SIZE) -> Tuple[np.ndarray, float]:
    """Redimensiona conservando la relación de aspecto. Devuelve la imagen y la escala aplicada."""
    h, w = img.shape[:2]
    scale = target / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    pil = Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR)
    return np.array(pil), scale


def pad_to_square(img: np.ndarray, target: int = TARGET_SIZE) -> np.ndarray:
    """Rellena con ceros hasta target x target (esquina sup. izq.)."""
    h, w = img.shape[:2]
    out = np.zeros((target, target, img.shape[2]), dtype=img.dtype)
    out[:h, :w] = img
    return out


def normalize_to_unit(img: np.ndarray) -> np.ndarray:
    """Lleva la imagen a [0, 1] con percentiles 0.5/99.5 para robustez en radiografías."""
    arr = img.astype(np.float32)
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip(arr, lo, hi)
    if hi - lo < 1e-6:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def mask_to_png_bytes(mask: np.ndarray) -> bytes:
    """Convierte una máscara binaria HxW a PNG bytes (255 = primer plano)."""
    import io

    arr = (mask.astype(np.uint8) * 255)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def dice_score(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    inter = np.logical_and(pred_b, gt_b).sum()
    s = pred_b.sum() + gt_b.sum()
    if s == 0:
        return 1.0
    return float(2.0 * inter / s)
