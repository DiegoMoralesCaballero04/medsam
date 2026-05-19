"""Pipeline de entrenamiento simulado con augmentaciones.

En un proyecto real, `entrenar` ejecutaría el fine-tuning de la CNN
con las augmentaciones elegidas sobre el dataset de radiografías.
Aquí simulamos métricas realistas para poder cerrar el ciclo del agente
sin depender de GPU ni de datos etiquetados adicionales.
"""
from __future__ import annotations

import random
from typing import Dict, List


_MEJORA_POR_AUG: Dict[str, Dict[str, float]] = {
    "HorizontalFlip":           {"accuracy": 0.03, "precision": 0.02, "recall": 0.04},
    "VerticalFlip":             {"accuracy": 0.01, "precision": 0.01, "recall": 0.01},
    "Rotate":                   {"accuracy": 0.02, "precision": 0.02, "recall": 0.02},
    "ShiftScaleRotate":         {"accuracy": 0.025, "precision": 0.02, "recall": 0.03},
    "RandomBrightnessContrast": {"accuracy": 0.035, "precision": 0.03, "recall": 0.04},
    "RandomGamma":              {"accuracy": 0.015, "precision": 0.01, "recall": 0.02},
    "CLAHE":                    {"accuracy": 0.02, "precision": 0.025, "recall": 0.015},
    "GaussianBlur":             {"accuracy": 0.01, "precision": 0.01, "recall": 0.01},
    "GaussNoise":               {"accuracy": 0.015, "precision": 0.01, "recall": 0.02},
    "MotionBlur":               {"accuracy": 0.008, "precision": 0.005, "recall": 0.01},
    "ElasticTransform":         {"accuracy": 0.02, "precision": 0.015, "recall": 0.025},
    "GridDistortion":           {"accuracy": 0.012, "precision": 0.01, "recall": 0.015},
    "RandomCrop":               {"accuracy": 0.018, "precision": 0.015, "recall": 0.02},
    "CenterCrop":               {"accuracy": 0.01, "precision": 0.008, "recall": 0.012},
    "Normalize":                {"accuracy": 0.025, "precision": 0.02, "recall": 0.03},
}

_DIMINISHING_RETURN = 0.6  # cada ciclo sucesivo gana un 60 % de lo anterior


class TrainingPipeline:
    """Simula el entrenamiento de un clasificador CNN con augmentaciones."""

    def __init__(self, baseline_metrics: Dict[str, float] | None = None, ciclo: int = 0):
        self.baseline = baseline_metrics or {
            "accuracy": 0.62,
            "precision": 0.58,
            "recall": 0.55,
        }
        self.ciclo = ciclo  # para aplicar rendimientos decrecientes

    def entrenar(self, augmentations: List[str], epochs: int = 10) -> Dict[str, float]:
        """Devuelve métricas simuladas tras entrenar con las augmentaciones dadas."""
        nuevas = dict(self.baseline)
        factor = _DIMINISHING_RETURN ** self.ciclo

        for aug in augmentations:
            mejora = _MEJORA_POR_AUG.get(aug, {"accuracy": 0.005, "precision": 0.005, "recall": 0.005})
            for metrica, delta in mejora.items():
                ruido = random.uniform(-0.005, 0.005)
                nuevas[metrica] = min(1.0, nuevas[metrica] + delta * factor + ruido)

        nuevas["f1"] = (
            2 * nuevas["precision"] * nuevas["recall"]
            / (nuevas["precision"] + nuevas["recall"] + 1e-9)
        )
        return {k: round(v, 4) for k, v in nuevas.items()}
