"""Día 3 — Clasificación zero-shot con Gemini API.

Recorre el mismo subconjunto del Día 2, lanza la API de Gemini con un prompt zero-shot
y guarda el resultado en CSV. Al final calcula accuracy, precision y recall contra
las etiquetas reales (data/labels.csv: filename,region,etiqueta_real).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict

from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gemini_module.classifier import GeminiClassifier  # noqa: E402
from gemini_module.prompts import prompt_posicion  # noqa: E402


def load_labels(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            out[row["filename"]] = {
                "region": row.get("region", "mano"),
                "etiqueta_real": row["etiqueta_real"].strip().lower() in {"1", "true", "si", "sí"},
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/labels.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "data/predictions_gemini.csv")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-1.5-flash"))
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Define GEMINI_API_KEY en tu entorno antes de ejecutar.")

    labels = load_labels(args.labels)
    classifier = GeminiClassifier(api_key, model_name=args.model)

    imagenes = sorted([p for p in args.input.iterdir()
                       if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])[: args.limit]
    if not imagenes:
        raise SystemExit(f"No hay imágenes en {args.input}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "region", "etiqueta_predicha", "confianza", "respuesta_cruda"])

        y_true, y_pred = [], []
        confusos = []

        for img in tqdm(imagenes, desc="Clasificando"):
            meta = labels.get(img.name, {})
            region = meta.get("region", "mano")
            prompt = prompt_posicion(region)
            try:
                r = classifier.classify(img, prompt)
            except Exception as exc:  # noqa: BLE001
                writer.writerow([img.name, region, "", "", f"ERROR: {exc}"])
                time.sleep(1.0)
                continue
            writer.writerow([img.name, region, int(r["label"]), r["confidence"], r["raw"][:200]])

            if "etiqueta_real" in meta:
                y_true.append(int(meta["etiqueta_real"]))
                y_pred.append(int(r["label"]))
                if int(meta["etiqueta_real"]) != int(r["label"]):
                    confusos.append((img.name, region, meta["etiqueta_real"], r["label"], r["raw"][:200]))

            time.sleep(0.4)  # respeto al rate-limit

    if y_true:
        print("\n=== Métricas zero-shot Gemini ===")
        print(f"n           = {len(y_true)}")
        print(f"accuracy    = {accuracy_score(y_true, y_pred):.3f}")
        print(f"precision   = {precision_score(y_true, y_pred, zero_division=0):.3f}")
        print(f"recall      = {recall_score(y_true, y_pred, zero_division=0):.3f}")
        print(classification_report(y_true, y_pred, zero_division=0))

        confusos_path = args.out.with_name("confusos_gemini.csv")
        with confusos_path.open("w") as f:
            f.write("filename,region,etiqueta_real,etiqueta_predicha,respuesta\n")
            for row in confusos:
                f.write(",".join(str(x) for x in row) + "\n")
        print(f"Casos confusos guardados en {confusos_path}")
    else:
        print("\n⚠ No había etiquetas reales: solo se han registrado las predicciones.")


if __name__ == "__main__":
    main()
