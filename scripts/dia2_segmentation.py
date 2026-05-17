"""Día 2 — Segmentación masiva con MedSAM sobre 50-100 radiografías.

Estrategia de prompting:
    * Si existe un CSV `data/bboxes.csv` con columnas filename,x1,y1,x2,y2 se usan esos
      bounding boxes como prompt (caso ideal).
    * Si no, se usa un bbox automático que recorta los percentiles 5/95 de intensidad,
      lo que en la práctica funciona razonablemente bien en mano y pie.
    * Como red de seguridad, si falla la heurística, se cae al bbox que cubre toda la imagen.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medsam_module.segmentation import MedSAMSegmenter  # noqa: E402
from medsam_module.utils import load_image_rgb, mask_to_png_bytes  # noqa: E402


def auto_bbox_from_intensity(image_path: Path) -> list[int]:
    """Bbox heurístico: zona de la imagen con intensidad por encima del percentil 50."""
    img = np.array(Image.open(image_path).convert("L"))
    thr = np.percentile(img, 50)
    ys, xs = np.where(img > thr)
    if ys.size == 0:
        h, w = img.shape
        return [0, 0, w - 1, h - 1]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def load_bboxes_csv(path: Path) -> dict[str, list[int]]:
    if not path.exists():
        return {}
    out = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            out[row["filename"]] = [int(row[k]) for k in ("x1", "y1", "x2", "y2")]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/masks")
    parser.add_argument("--bboxes", type=Path, default=ROOT / "data/bboxes.csv")
    parser.add_argument("--limit", type=int, default=100, help="Máximo de imágenes a procesar")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "checkpoints/medsam-vit-base")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    bboxes = load_bboxes_csv(args.bboxes)
    segmenter = MedSAMSegmenter(checkpoint=str(args.checkpoint), device="cpu")

    fails_path = args.output.parent / "casos_fallo.csv"
    fails = []

    imagenes = sorted([p for p in args.input.iterdir()
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}])[: args.limit]
    if not imagenes:
        print(f"⚠  No hay imágenes en {args.input}")
        return

    t0 = time.time()
    for img_path in tqdm(imagenes, desc="Segmentando"):
        bbox = bboxes.get(img_path.name) or auto_bbox_from_intensity(img_path)
        try:
            img = load_image_rgb(img_path)
            mask = segmenter.segment(img, bbox=bbox)
            (args.output / f"{img_path.stem}_mask.png").write_bytes(mask_to_png_bytes(mask))
            # Heurística de "fallo": máscara casi vacía o casi llena → posiblemente mala segmentación
            ratio = mask.sum() / mask.size
            if ratio < 0.01 or ratio > 0.9:
                fails.append((img_path.name, f"ratio_pixeles={ratio:.3f}"))
        except Exception as exc:  # noqa: BLE001
            fails.append((img_path.name, f"excepcion={exc}"))

    with fails_path.open("w") as f:
        f.write("filename,motivo\n")
        for n, m in fails:
            f.write(f"{n},{m}\n")

    print(f"\n✅ {len(imagenes) - len(fails)}/{len(imagenes)} segmentadas.")
    print(f"   ⏱  {time.time() - t0:.1f}s — fallos listados en {fails_path}")


if __name__ == "__main__":
    main()
