"""Día 1 — Catálogo de augmentaciones disponibles en Albumentations.

Cada entrada define:
  - description : qué hace la transformación
  - corrige     : tipo de debilidad del modelo que mitiga
  - errores_tipicos: patrones de error en la matriz de confusión que sugieren usarla
  - params      : parámetros por defecto razonables para radiografías
"""
from __future__ import annotations

from typing import Any, Dict

CATALOGO: Dict[str, Dict[str, Any]] = {
    # ── Volteos ──────────────────────────────────────────────────────────────
    "HorizontalFlip": {
        "description": "Volteo horizontal de la imagen.",
        "corrige": "Sesgo de lateralidad: el modelo aprende a reconocer solo manos/pies izquierdos.",
        "errores_tipicos": ["alta_tasa_FN_en_imagen_derecha", "desequilibrio_orientacion"],
        "params": {"p": 0.5},
    },
    "VerticalFlip": {
        "description": "Volteo vertical de la imagen.",
        "corrige": "Sesgo de orientación superior/inferior (útil en tórax invertido).",
        "errores_tipicos": ["confusion_sup_inf", "torax_invertido_FP"],
        "params": {"p": 0.2},
    },
    # ── Rotaciones y afines ──────────────────────────────────────────────────
    "Rotate": {
        "description": "Rotación aleatoria ±N grados.",
        "corrige": "Sensibilidad a la rotación leve del paciente durante la toma.",
        "errores_tipicos": ["alta_FP_imagen_rotada", "baja_recall_rotacion"],
        "params": {"limit": 15, "p": 0.5},
    },
    "ShiftScaleRotate": {
        "description": "Desplazamiento + escala + rotación simultáneos.",
        "corrige": "Variabilidad de posición y tamaño de la región anatómica en la placa.",
        "errores_tipicos": ["FP_periferia", "baja_precision_escala"],
        "params": {"shift_limit": 0.05, "scale_limit": 0.1, "rotate_limit": 10, "p": 0.5},
    },
    # ── Brillo y contraste ───────────────────────────────────────────────────
    "RandomBrightnessContrast": {
        "description": "Variación aleatoria de brillo y contraste.",
        "corrige": "Variabilidad de exposición entre diferentes equipos de rayos X.",
        "errores_tipicos": ["FN_imagen_sobreexpuesta", "FN_imagen_subexpuesta"],
        "params": {"brightness_limit": 0.2, "contrast_limit": 0.2, "p": 0.5},
    },
    "RandomGamma": {
        "description": "Corrección gamma aleatoria.",
        "corrige": "Diferencias de calibración de detector entre hospitales.",
        "errores_tipicos": ["baja_accuracy_hospitales_distintos"],
        "params": {"gamma_limit": (80, 120), "p": 0.3},
    },
    "CLAHE": {
        "description": "Ecualización adaptativa local del histograma.",
        "corrige": "Imágenes con bajo contraste local que ocultan detalles anatómicos.",
        "errores_tipicos": ["FN_imagen_bajo_contraste", "baja_recall_estructuras_finas"],
        "params": {"clip_limit": 4.0, "tile_grid_size": (8, 8), "p": 0.3},
    },
    # ── Ruido y blur ─────────────────────────────────────────────────────────
    "GaussianBlur": {
        "description": "Desenfoque gaussiano.",
        "corrige": "Sobreajuste a texturas de alta frecuencia irrelevantes.",
        "errores_tipicos": ["overfitting_textura", "alta_varianza_prediccion"],
        "params": {"blur_limit": (3, 7), "p": 0.2},
    },
    "GaussNoise": {
        "description": "Ruido gaussiano aditivo.",
        "corrige": "Robustez ante el ruido del detector (especialmente en dosis bajas).",
        "errores_tipicos": ["FP_artefacto_ruido", "baja_precision_equipo_antiguo"],
        "params": {"var_limit": (10, 50), "p": 0.3},
    },
    "MotionBlur": {
        "description": "Desenfoque de movimiento.",
        "corrige": "Artefactos de movimiento del paciente durante la exposición.",
        "errores_tipicos": ["FN_imagen_movida", "baja_recall_paciente_pediatrico"],
        "params": {"blur_limit": 7, "p": 0.1},
    },
    # ── Deformaciones geométricas ────────────────────────────────────────────
    "ElasticTransform": {
        "description": "Transformación elástica (deformación suave no rígida).",
        "corrige": "Variabilidad anatómica natural entre pacientes.",
        "errores_tipicos": ["baja_generalizacion_morfologia", "FN_anatomia_atipica"],
        "params": {"alpha": 1, "sigma": 50, "p": 0.2},
    },
    "GridDistortion": {
        "description": "Distorsión de cuadrícula.",
        "corrige": "Distorsión del borde del detector o del chasis de la placa.",
        "errores_tipicos": ["FP_borde_distorsionado"],
        "params": {"num_steps": 5, "distort_limit": 0.3, "p": 0.2},
    },
    # ── Recortes ─────────────────────────────────────────────────────────────
    "RandomCrop": {
        "description": "Recorte aleatorio de la imagen.",
        "corrige": "Dependencia del encuadre exacto de la radiografía.",
        "errores_tipicos": ["FP_encuadre_incorrecto", "baja_accuracy_colimacion_variable"],
        "params": {"height": 224, "width": 224, "p": 0.5},
    },
    "CenterCrop": {
        "description": "Recorte centrado.",
        "corrige": "Énfasis en la región central donde suele estar la zona anatómica.",
        "errores_tipicos": ["FP_bordes_irrelevantes"],
        "params": {"height": 224, "width": 224},
    },
    # ── Normalización ────────────────────────────────────────────────────────
    "Normalize": {
        "description": "Normalización de media y desviación estándar.",
        "corrige": "Divergencia de distribución entre datasets de entrenamiento y producción.",
        "errores_tipicos": ["degradacion_produccion", "baja_accuracy_transfer"],
        "params": {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225), "p": 1.0},
    },
}


def describe_catalogue() -> str:
    """Devuelve una descripción en texto plano del catálogo para incluir en prompts."""
    lines = ["Augmentaciones disponibles en Albumentations:"]
    for nombre, info in CATALOGO.items():
        lines.append(
            f"  - {nombre}: {info['description']} "
            f"[Corrige: {info['corrige']}]"
        )
    return "\n".join(lines)


def get_augmentation_by_name(name: str) -> Dict[str, Any] | None:
    return CATALOGO.get(name)


def names() -> list[str]:
    return list(CATALOGO.keys())
