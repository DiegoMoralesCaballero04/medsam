"""Clasifica las imágenes reales de Kaggle con Gemini, respetando el rate-limit.

- Retoma donde quedó: omite imágenes ya clasificadas con éxito.
- En caso de 429, extrae el tiempo de espera del mensaje y duerme.
- Al final muestra métricas reales contra labels.csv.
"""
from __future__ import annotations

import csv
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "proyecto_radiografias.settings")

import django
django.setup()

import google.generativeai as genai
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score

from gemini_module.prompts import prompt_posicion

PREDICTIONS_CSV = ROOT / "data" / "predictions_gemini.csv"
LABELS_CSV = ROOT / "data" / "labels.csv"
MEDIA_ROOT = ROOT / "data"


def cargar_ya_clasificados() -> set[str]:
    if not PREDICTIONS_CSV.exists():
        return set()
    with PREDICTIONS_CSV.open() as f:
        return {
            row["filename"]
            for row in csv.DictReader(f)
            if row.get("etiqueta_predicha") and not row.get("respuesta_cruda", "").startswith("ERROR")
        }


def cargar_labels() -> dict[str, int]:
    if not LABELS_CSV.exists():
        return {}
    with LABELS_CSV.open() as f:
        return {
            row["filename"]: int(row["etiqueta_real"])
            for row in csv.DictReader(f)
        }


def extraer_retry_seconds(error_msg: str) -> int:
    m = re.search(r"retry.*?(\d+)\s*s", str(error_msg), re.IGNORECASE)
    if m:
        secs = int(m.group(1))
        # Cap at 120s — anything larger is a daily quota exhausted, not a per-minute limit
        return min(secs + 2, 120)
    return 60


def es_cuota_diaria_agotada(error_msg: str) -> bool:
    msg = str(error_msg).lower()
    return "quota" in msg and ("daily" in msg or "per day" in msg or "exceeded" in msg)


def clasificar_con_retry(model, img_path: Path, prompt: str, max_reintentos: int = 5) -> dict:
    for intento in range(max_reintentos):
        try:
            img = Image.open(img_path).convert("RGB")
            response = model.generate_content(
                [prompt, img],
                generation_config={"temperature": 0.0, "max_output_tokens": 4096},
            )
            raw = (response.text or "").strip()
            parsed = _parse_json(raw)
            return {
                "raw": raw,
                "label": bool(parsed.get("posicion_correcta", False)),
                "confidence": parsed.get("confianza"),
            }
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "ResourceExhausted" in msg or "RESOURCE_EXHAUSTED" in msg:
                espera = extraer_retry_seconds(msg)
                if es_cuota_diaria_agotada(msg) or espera >= 119:
                    print(f"\n   ❌ Cuota diaria agotada. Reinicia mañana o usa otra API key.", flush=True)
                    raise SystemExit(1)
                print(f"\n   ⏳ Rate limit — esperando {espera}s antes de reintentar…", flush=True)
                time.sleep(espera)
            else:
                return {"raw": f"ERROR: {exc}", "label": False, "confidence": None}
    return {"raw": "ERROR: max reintentos agotados", "label": False, "confidence": None}


def _parse_json(text: str) -> dict:
    import json
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*", "", cleaned).strip().rstrip("`").strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except Exception:
        return {}


def main():
    api_key = os.environ.get("GEMINI_API_KEY", "")
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    if not api_key:
        raise SystemExit("❌ Define GEMINI_API_KEY en .env")

    import warnings
    warnings.filterwarnings("ignore")
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    labels = cargar_labels()
    ya_hechos = cargar_ya_clasificados()

    # Imágenes kaggle en data/raw/ no clasificadas aún
    raw_dir = ROOT / "data" / "raw"
    imagenes = sorted([
        p for p in raw_dir.iterdir()
        if p.suffix.lower() in {".jpeg", ".jpg", ".png"}
        and p.name.startswith("kaggle")
        and p.name not in ya_hechos
    ])

    if not imagenes:
        print("✅ Todas las imágenes ya están clasificadas.")
        _mostrar_metricas(labels)
        return

    print(f"→ {len(ya_hechos)} ya clasificadas. Quedan {len(imagenes)} por procesar.")
    print(f"  Modelo: {model_name}\n")

    # Abre CSV en modo append para continuar donde quedó
    file_nuevo = not PREDICTIONS_CSV.exists()
    with PREDICTIONS_CSV.open("a", newline="") as f:
        writer = csv.writer(f)
        if file_nuevo:
            writer.writerow(["filename", "region", "etiqueta_predicha", "confianza", "respuesta_cruda"])

        for i, img_path in enumerate(imagenes, 1):
            prompt = prompt_posicion("torax")
            resultado = clasificar_con_retry(model, img_path, prompt)
            exito = not resultado["raw"].startswith("ERROR")
            simbolo = "✓" if exito else "✗"
            print(
                f"[{i:3}/{len(imagenes)}] {simbolo} {img_path.name[:50]:50s} "
                f"→ {int(resultado['label'])} (conf={resultado['confidence']})",
                flush=True,
            )
            writer.writerow([
                img_path.name, "torax",
                int(resultado["label"]) if exito else "",
                resultado["confidence"] or "",
                resultado["raw"][:300],
            ])
            f.flush()
            if exito:
                time.sleep(0.5)  # pausa mínima entre llamadas exitosas

    print("\n" + "="*60)
    _mostrar_metricas(labels)


def _mostrar_metricas(labels: dict):
    if not PREDICTIONS_CSV.exists():
        return
    with PREDICTIONS_CSV.open() as f:
        preds_csv = list(csv.DictReader(f))

    y_true, y_pred = [], []
    for row in preds_csv:
        if not row.get("etiqueta_predicha") or row["respuesta_cruda"].startswith("ERROR"):
            continue
        fname = row["filename"]
        if fname in labels:
            y_true.append(labels[fname])
            y_pred.append(int(row["etiqueta_predicha"]))

    if not y_true:
        print("⚠  Sin datos suficientes para calcular métricas aún.")
        return

    print(f"=== Métricas Gemini zero-shot sobre radiografías reales Kaggle ===")
    print(f"n           = {len(y_true)}")
    print(f"accuracy    = {accuracy_score(y_true, y_pred):.3f}")
    print(f"precision   = {precision_score(y_true, y_pred, zero_division=0):.3f}")
    print(f"recall      = {recall_score(y_true, y_pred, zero_division=0):.3f}")
    print(classification_report(y_true, y_pred, zero_division=0))


if __name__ == "__main__":
    main()
