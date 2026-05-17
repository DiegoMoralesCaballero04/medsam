"""Día 1 — Configuración del entorno + exploración de MedSAM.

Pasos automatizados:
    1. Comprueba que las dependencias (torch, segment_anything, PIL, transformers) se importan.
    2. Verifica la existencia de los pesos preentrenados de MedSAM.
    3. Carga el modelo y lo aplica a una radiografía de ejemplo.
    4. Guarda la máscara generada en data/masks/_dia1_demo.png y escribe un log.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_imports() -> None:
    paquetes = ["torch", "PIL", "transformers", "django", "google.generativeai"]
    print("→ Comprobando imports …")
    for p in paquetes:
        try:
            importlib.import_module(p)
            print(f"   ✓ {p}")
        except ImportError as exc:
            print(f"   ✗ {p}: {exc}")
            raise


def run_demo(image_path: Path, checkpoint: Path, output: Path) -> None:
    from medsam_module.segmentation import MedSAMSegmenter
    from medsam_module.utils import load_image_rgb

    print(f"→ Cargando MedSAM desde {checkpoint} …")
    segmenter = MedSAMSegmenter(checkpoint=str(checkpoint), device="cpu")

    print(f"→ Inferencia sobre {image_path} …")
    img = load_image_rgb(image_path)
    h, w = img.shape[:2]
    # Prompt por defecto: bbox que cubre toda la imagen (luego en Día 2 se afina)
    mask_png, _ = segmenter.segment_to_png(image_path, bbox=[0, 0, w - 1, h - 1])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(mask_png)
    print(f"   ✓ Máscara guardada en {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--imagen", type=Path, default=ROOT / "data/raw/ejemplo.png")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "checkpoints/medsam-vit-base")
    parser.add_argument("--salida", type=Path, default=ROOT / "data/masks/_dia1_demo.png")
    args = parser.parse_args()

    check_imports()

    if not args.imagen.exists():
        print(f"⚠  No existe la imagen demo {args.imagen}. Coloca una radiografía y reintenta.")
        return
    if not args.checkpoint.exists():
        print(f"⚠  Faltan los pesos en {args.checkpoint}. Descárgalos de la web oficial de MedSAM.")
        return

    run_demo(args.imagen, args.checkpoint, args.salida)
    print("\n✅ Día 1 completado.")


if __name__ == "__main__":
    main()
