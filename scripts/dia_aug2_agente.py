"""Día 2 — Construcción y prueba del AgenteAugmentation.

Tareas:
  1. Instancia AgenteAugmentation con y sin API key.
  2. Llama a analyze() con varios escenarios de métricas.
  3. Llama a recomendar() (o fallback sin key) y muestra las recomendaciones.
  4. Llama a decide_augmentations() y verifica que el resultado es válido.
  5. Llama a reentrenar() y muestra las métricas resultantes.
  6. Guarda un informe JSON en docs/dia2_agent_test.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


ESCENARIOS = [
    {
        "nombre": "recall_bajo",
        "confusion": {"tp": 20, "fp": 10, "fn": 30, "tn": 40},
        "metrics": {"accuracy": 0.60, "precision": 0.67, "recall": 0.40},
        "region": "mano",
    },
    {
        "nombre": "precision_baja",
        "confusion": {"tp": 35, "fp": 25, "fn": 5, "tn": 35},
        "metrics": {"accuracy": 0.70, "precision": 0.58, "recall": 0.88},
        "region": "pie",
    },
    {
        "nombre": "ambas_metricas_bajas",
        "confusion": {"tp": 15, "fp": 20, "fn": 25, "tn": 40},
        "metrics": {"accuracy": 0.55, "precision": 0.43, "recall": 0.38},
        "region": "torax",
    },
]


def main() -> None:
    from augmentation_agent.agent import AgenteAugmentation
    from augmentation_agent.training import TrainingPipeline

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("⚠  GEMINI_API_KEY no configurada — se usarán recomendaciones de fallback")

    resultados = []

    for esc in ESCENARIOS:
        print(f"\n{'─'*60}")
        print(f"Escenario: {esc['nombre']} (región: {esc['region']})")
        print(f"{'─'*60}")

        pipeline = TrainingPipeline(baseline_metrics=esc["metrics"], ciclo=0)
        agente = AgenteAugmentation(
            gemini_api_key=api_key,
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
            training_pipeline=pipeline,
        )

        # 1. analyze
        analisis = agente.analyze(esc["confusion"], esc["metrics"], esc["region"])
        print(f"Análisis:\n  {analisis}")

        # 2. recomendar
        if api_key:
            recs_raw = agente.recomendar(analisis)
        else:
            recs_raw = agente._fallback_recommendations(esc["metrics"])
        print(f"Recomendaciones LLM: {recs_raw}")

        # 3. decide
        elegidas = agente.decide_augmentations(recs_raw)
        print(f"Augmentaciones elegidas: {elegidas}")

        # 4. reentrenar
        nuevas = agente.reentrenar(elegidas)
        print(f"Métricas antes : {esc['metrics']}")
        print(f"Métricas después: {nuevas}")

        resultados.append({
            "escenario": esc["nombre"],
            "region": esc["region"],
            "metricas_antes": esc["metrics"],
            "analisis": analisis,
            "augmentaciones_elegidas": elegidas,
            "metricas_despues": nuevas,
        })

    out = ROOT / "docs" / "dia2_agent_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✓ Informe guardado en {out}")
    print("\n✅ Día 2 (augmentación) completado.")


if __name__ == "__main__":
    main()
