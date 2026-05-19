"""Día 2 — Prompts para el LLM (Gemini) dentro del agente de augmentación."""
from __future__ import annotations

from .augmentations import describe_catalogue


def prompt_recomendar_augmentaciones(analisis_texto: str) -> str:
    """Construye el prompt que se envía a Gemini para obtener recomendaciones de augmentación."""
    catalogo = describe_catalogue()
    return (
        "Eres un experto en visión por computadora y entrenamiento de modelos de clasificación "
        "de imágenes médicas (radiografías). Tu tarea es analizar el rendimiento actual del "
        "modelo y recomendar técnicas de data augmentation para corregir sus debilidades.\n\n"
        f"=== ANÁLISIS ACTUAL DEL MODELO ===\n{analisis_texto}\n\n"
        f"=== {catalogo} ===\n\n"
        "Basándote en el análisis, selecciona las 3-5 augmentaciones MÁS RELEVANTES para "
        "corregir los problemas identificados. Responde en JSON estricto con este formato exacto, "
        "sin texto adicional:\n"
        '{"recomendaciones": ['
        '{"nombre": "NombreAugmentation", "razon": "Por qué corrige el problema", "prioridad": 1},'
        "...]}\n"
        "Ordena por prioridad (1 = más importante). Solo usa nombres del catálogo proporcionado."
    )


def prompt_verificar_recomendacion(problema: str, augmentacion: str) -> str:
    """Prompt para verificar si una augmentación realmente soluciona el problema dado."""
    return (
        f"¿La augmentación '{augmentacion}' es adecuada para corregir el siguiente problema "
        f"en un clasificador de radiografías: '{problema}'?\n"
        "Responde en JSON: "
        '{"adecuada": true|false, "confianza": 0.0-1.0, "alternativa": "NombreOpcional|null"}'
    )
