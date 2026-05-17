"""Día 4 — Comparativa MedSAM + Gemini vs CNNs entrenadas (Grupos 2 y 3).

Lee las predicciones de cada equipo en `data/predictions_*.csv` y las etiquetas reales
en `data/labels.csv`. Saca una tabla con accuracy/precision/recall por modelo y la
guarda como tabla Markdown lista para pegar en `docs/informe_tecnico.md`.

Convención esperada:
    data/labels.csv                  → filename,region,etiqueta_real
    data/predictions_gemini.csv      → filename,region,etiqueta_predicha,…
    data/predictions_grupo2.csv      → filename,etiqueta_predicha
    data/predictions_grupo3.csv      → filename,etiqueta_predicha
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from sklearn.metrics import accuracy_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_labels(path: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            out[row["filename"]] = int(
                row["etiqueta_real"].strip().lower() in {"1", "true", "si", "sí"}
            )
    return out


def load_predictions(path: Path) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not path.exists():
        return out
    with path.open() as f:
        for row in csv.DictReader(f):
            if not row.get("etiqueta_predicha"):
                continue
            out[row["filename"]] = int(row["etiqueta_predicha"])
    return out


def evaluate(name: str, preds: Dict[str, int], gt: Dict[str, int]) -> Tuple[str, dict] | None:
    comunes = sorted(set(preds) & set(gt))
    if not comunes:
        return None
    y_true = [gt[k] for k in comunes]
    y_pred = [preds[k] for k in comunes]
    return name, {
        "n": len(comunes),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }


def as_markdown(rows: List[Tuple[str, dict]]) -> str:
    out = [
        "| Modelo | n | Accuracy | Precision | Recall |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in rows:
        out.append(
            f"| {name} | {m['n']} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} |"
        )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, default=ROOT / "data/labels.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/tabla_comparativa.md")
    args = parser.parse_args()

    gt = load_labels(args.labels)
    if not gt:
        raise SystemExit("data/labels.csv vacío o no encontrado.")

    candidatos = {
        "Gemini zero-shot": ROOT / "data/predictions_gemini.csv",
        "CNN Grupo 2": ROOT / "data/predictions_grupo2.csv",
        "CNN Grupo 3": ROOT / "data/predictions_grupo3.csv",
    }

    filas = []
    for nombre, path in candidatos.items():
        preds = load_predictions(path)
        result = evaluate(nombre, preds, gt)
        if result is not None:
            filas.append(result)
            print(f"✓ {nombre}: n={result[1]['n']}, acc={result[1]['accuracy']:.3f}")
        else:
            print(f"⚠ {nombre}: sin datos en {path.name}, omitido")

    if not filas:
        raise SystemExit("Ningún modelo tenía predicciones evaluables.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(as_markdown(filas) + "\n", encoding="utf-8")
    print(f"\nTabla escrita en {args.out}\n")
    print(as_markdown(filas))


if __name__ == "__main__":
    main()
