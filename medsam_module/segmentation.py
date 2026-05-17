"""Wrapper de inferencia sobre MedSAM con prompts de tipo bounding box o puntos.

Usamos los pesos de Hugging Face `wanglab/medsam-vit-base` (formato `transformers`).
La arquitectura subyacente es la misma que la del checkpoint .pth original
(ViT-B finetuneado sobre 1.5M de imágenes médicas), solo cambia la API de carga.
Para imagen médica los autores recomiendan **bounding box** como prompt principal.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import SamModel, SamProcessor

from .utils import dice_score, load_image_rgb, mask_to_png_bytes


class MedSAMSegmenter:
    """Singleton ligero: cargar los pesos cuesta varios segundos."""

    _instance: "MedSAMSegmenter | None" = None

    def __init__(self, checkpoint: str, device: str = "cpu"):
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"No se encuentra MedSAM en {ckpt_path}. Descárgalo con:\n"
                "  scripts/download_medsam.sh    (o desde Hugging Face wanglab/medsam-vit-base)"
            )
        self.device = device
        self.processor = SamProcessor.from_pretrained(str(ckpt_path))
        self.model = SamModel.from_pretrained(str(ckpt_path)).to(device)
        self.model.eval()

    # ------------------------------------------------------------------ singleton
    @classmethod
    def get_instance(cls) -> "MedSAMSegmenter":
        if cls._instance is None:
            from django.conf import settings

            cls._instance = cls(
                checkpoint=settings.MEDSAM_CHECKPOINT,
                device=settings.MEDSAM_DEVICE,
            )
        return cls._instance

    # ----------------------------------------------------------------- inferencia
    @torch.no_grad()
    def segment(
        self,
        image_rgb: np.ndarray,
        bbox: Optional[List[int]] = None,
        points: Optional[List[List[int]]] = None,
    ) -> np.ndarray:
        """Devuelve la máscara binaria a la resolución original.

        bbox: [x1, y1, x2, y2] en píxeles originales.
        points: [[x, y, label], ...] donde label=1 (positivo) o 0 (negativo).
        """
        h0, w0 = image_rgb.shape[:2]
        pil_img = Image.fromarray(image_rgb)

        if bbox is None and points is None:
            bbox = [0, 0, w0 - 1, h0 - 1]

        input_boxes = [[list(bbox)]] if bbox is not None else None
        input_points = None
        input_labels = None
        if points is not None:
            pts = np.array(points, dtype=np.float32)
            input_points = [[pts[:, :2].tolist()]]
            input_labels = [[pts[:, 2].astype(int).tolist()]]

        inputs = self.processor(
            pil_img,
            input_boxes=input_boxes,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs, multimask_output=False)

        masks = self.processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )
        # masks: lista (batch) de tensores [n_prompts, n_masks, H, W]
        mask = masks[0][0, 0].numpy().astype(np.uint8)
        return mask

    # ----------------------------------------------------------------- helpers
    def segment_to_png(
        self,
        image_path: Path,
        bbox: Optional[List[int]] = None,
        points: Optional[List[List[int]]] = None,
        gt_mask: Optional[np.ndarray] = None,
    ) -> Tuple[bytes, Optional[float]]:
        img = load_image_rgb(image_path)
        mask = self.segment(img, bbox=bbox, points=points)
        dice = dice_score(mask, gt_mask) if gt_mask is not None else None
        return mask_to_png_bytes(mask), dice
