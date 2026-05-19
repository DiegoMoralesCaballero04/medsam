"""Pobla la base de datos con radiografías de demostración y predicciones ficticias.

Crea imágenes sintéticas en escala de grises que simulan radiografías y las sube
como objetos Django con etiquetas reales y predicciones Gemini de ejemplo.
"""
from __future__ import annotations

import os
import sys
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "proyecto_radiografias.settings")

import django
django.setup()

import numpy as np
from django.core.files.base import ContentFile
from PIL import Image, ImageDraw, ImageFilter

from radiografias.models import MascaraSegmentacion, PrediccionGemini, Radiografia


DEMO_CASES = [
    # (region, etiqueta_real, prediccion_gemini, confianza, descripcion)
    ("mano",  True,  True,  0.92, "Mano frontal correctamente posicionada"),
    ("mano",  True,  True,  0.88, "Mano PA, cinco dedos visibles y separados"),
    ("mano",  False, False, 0.81, "Mano con rotación lateral excesiva"),
    ("mano",  False, True,  0.61, "Mano parcialmente fuera del encuadre (FP Gemini)"),
    ("pie",   True,  True,  0.95, "Pie dorsoplantar sin rotación"),
    ("pie",   True,  False, 0.55, "Pie dorsoplantar correcto (FN Gemini)"),
    ("pie",   False, False, 0.78, "Pie con rotación lateral, metatarsianos superpuestos"),
    ("torax", True,  True,  0.90, "Tórax PA con omóplatos fuera del campo"),
    ("torax", True,  True,  0.85, "Tórax correctamente alineado"),
    ("torax", False, False, 0.72, "Tórax rotado, clavículas asimétricas"),
]


def _make_xray_image(region: str, correcto: bool, seed: int = 42) -> bytes:
    """Genera una imagen sintética en escala de grises que simula una radiografía."""
    rng = np.random.default_rng(seed)
    size = (256, 256)

    # Fondo oscuro
    base = rng.integers(10, 30, size, dtype=np.uint8)
    img_arr = base.copy().astype(np.float32)

    # Forma anatómica central según la región
    cx, cy = 128, 128
    if region == "mano":
        # Palma + cinco dedos
        for i in range(5):
            fx = cx - 40 + i * 20 + rng.integers(-3, 3)
            for y in range(cy - 60, cy + (30 if correcto else 10)):
                if 0 <= y < 256 and 0 <= fx < 256:
                    img_arr[y, max(0, fx-5):min(256, fx+5)] += rng.uniform(80, 140)
        # Palma
        img_arr[cy:cy+50, cx-45:cx+45] += rng.uniform(100, 160, (50, 90))
        if not correcto:
            img_arr = np.rot90(img_arr, k=1)
    elif region == "pie":
        # Metatarsianos
        for i in range(5):
            fx = cx - 30 + i * 15
            img_arr[cy - 40:cy + 40, fx:fx + 8] += rng.uniform(90, 150)
        # Tarso
        img_arr[cy:cy + 50, cx - 40:cx + 40] += rng.uniform(110, 170, (50, 80))
        if not correcto:
            img_arr = np.fliplr(img_arr) * 0.7 + np.rot90(img_arr) * 0.3
    else:  # torax
        # Caja torácica
        for rib in range(6):
            y = cy - 60 + rib * 20
            img_arr[y:y+4, cx-70:cx+70] += rng.uniform(60, 100)
        # Campos pulmonares
        img_arr[cy-60:cy+60, cx-65:cx-10] += rng.uniform(20, 50, (120, 55))
        img_arr[cy-60:cy+60, cx+10:cx+65] += rng.uniform(20, 50, (120, 55))
        # Columna
        img_arr[cy-70:cy+70, cx-5:cx+5] += rng.uniform(120, 180)
        if not correcto:
            img_arr = np.roll(img_arr, shift=30, axis=1)

    img_arr = np.clip(img_arr + rng.uniform(0, 15, size), 0, 255).astype(np.uint8)
    pil = Image.fromarray(img_arr, mode="L").filter(ImageFilter.GaussianBlur(1))
    buf = BytesIO()
    pil.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def seed():
    if Radiografia.objects.exists():
        print("Ya hay datos en la base de datos. Omitiendo seed.")
        print(f"  → {Radiografia.objects.count()} radiografías existentes.")
        return

    from gemini_module.prompts import prompt_posicion

    print(f"Creando {len(DEMO_CASES)} radiografías de demostración…")
    for i, (region, etiq_real, etiq_pred, confianza, desc) in enumerate(DEMO_CASES, start=1):
        img_bytes = _make_xray_image(region, etiq_real, seed=i * 7)
        fname = f"demo_{region}_{i:02d}.png"

        radio = Radiografia(region=region, etiqueta_real=etiq_real)
        radio.imagen.save(fname, ContentFile(img_bytes), save=False)
        radio.save()

        # Máscara sintética simple
        mask_bytes = _make_xray_image(region, True, seed=i * 13 + 1)
        mascara = MascaraSegmentacion(radiografia=radio, bbox=[30, 30, 220, 220])
        mascara.mascara.save(f"mask_{fname}", ContentFile(mask_bytes), save=False)
        mascara.save()

        # Predicción Gemini
        prompt = prompt_posicion(region)
        respuesta = (
            f'{{"posicion_correcta": {"true" if etiq_pred else "false"}, '
            f'"confianza": {confianza}, '
            f'"explicacion": "{desc}"}}'
        )
        PrediccionGemini.objects.create(
            radiografia=radio,
            prompt=prompt,
            respuesta_cruda=respuesta,
            etiqueta_predicha=etiq_pred,
            confianza=confianza,
        )

        estado = "✓" if etiq_real == etiq_pred else "✗"
        print(f"  {estado} [{i:02d}] {region:6s} real={int(etiq_real)} pred={int(etiq_pred)}  {desc}")

    print(f"\n✅ {Radiografia.objects.count()} radiografías cargadas en la base de datos.")
    print("   Abre http://localhost:25000 para verlas.")


if __name__ == "__main__":
    seed()
