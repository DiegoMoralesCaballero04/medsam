"""Importa el dataset Kaggle COVID-19 X-Ray a la base de datos Django.

Estructura esperada:
  data/kaggle_raw/xray_dataset_covid19/{train,test}/{NORMAL,PNEUMONIA}/*.jpeg

Mapeo de etiquetas:
  NORMAL    → etiqueta_real = 1  (posicionamiento correcto como torax PA)
  PNEUMONIA → etiqueta_real = 0  (imagen con alteración, usada como "incorrecta")

La región se fija a "torax" para todas las imágenes.
"""
from __future__ import annotations

import csv
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "proyecto_radiografias.settings")

import django
django.setup()

from django.core.files.base import ContentFile
from radiografias.models import MascaraSegmentacion, PrediccionGemini, Radiografia

KAGGLE_DIR = ROOT / "data" / "kaggle_raw" / "xray_dataset_covid19"
MAX_POR_CLASE = 30  # usa hasta 30 imágenes por clase (60 total)


def limpiar_datos_demo():
    total = Radiografia.objects.count()
    if total == 0:
        return
    print(f"→ Eliminando {total} registros anteriores (datos demo)…")
    Radiografia.objects.all().delete()
    print("   ✓ Base de datos limpia")


def importar(split: str, clase: str, etiqueta: bool, contador: list[int]) -> list[dict]:
    directorio = KAGGLE_DIR / split / clase
    if not directorio.exists():
        return []

    imagenes = sorted(directorio.glob("*.jpeg")) + sorted(directorio.glob("*.jpg")) + sorted(directorio.glob("*.png"))
    imagenes = imagenes[:MAX_POR_CLASE]

    filas_csv = []
    for img_path in imagenes:
        img_bytes = img_path.read_bytes()
        fname = f"kaggle_{split}_{clase.lower()}_{img_path.name}"

        radio = Radiografia(region="torax", etiqueta_real=etiqueta)
        radio.imagen.save(fname, ContentFile(img_bytes), save=False)
        radio.save()

        filas_csv.append({
            "filename": fname,
            "region": "torax",
            "etiqueta_real": int(etiqueta),
        })
        contador[0] += 1

    return filas_csv


def generar_labels_csv(filas: list[dict]):
    out = ROOT / "data" / "labels.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "region", "etiqueta_real"])
        writer.writeheader()
        writer.writerows(filas)
    print(f"   ✓ labels.csv actualizado ({len(filas)} entradas) → {out}")


def main():
    limpiar_datos_demo()

    print(f"\n→ Importando imágenes reales de Kaggle (máx {MAX_POR_CLASE}/clase)…")
    contador = [0]
    todas_las_filas = []

    for split in ("train", "test"):
        for clase, etiqueta in [("NORMAL", True), ("PNEUMONIA", False)]:
            filas = importar(split, clase, etiqueta, contador)
            if filas:
                print(f"   ✓ {split}/{clase}: {len(filas)} imágenes (etiqueta={int(etiqueta)})")
            todas_las_filas.extend(filas)

    generar_labels_csv(todas_las_filas)

    total = Radiografia.objects.count()
    normales = Radiografia.objects.filter(etiqueta_real=True).count()
    no_normales = Radiografia.objects.filter(etiqueta_real=False).count()

    print(f"\n✅ {total} radiografías importadas:")
    print(f"   NORMAL (etiqueta=1): {normales}")
    print(f"   PNEUMONIA (etiqueta=0): {no_normales}")
    print(f"\n   Abre http://localhost:25000 para verlas")
    print(f"   Para clasificar con Gemini:")
    print(f"   docker exec medsam-web-1 python /app/scripts/dia3_classification.py")


if __name__ == "__main__":
    main()
