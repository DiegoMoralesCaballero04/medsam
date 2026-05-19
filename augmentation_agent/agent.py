"""Día 2 — Clase AgenteAugmentation.

Ciclo completo:
  1. analyze()              → convierte métricas + matriz de confusión en texto
  2. recomendar()           → llama a Gemini con ese texto y obtiene augmentaciones
  3. decide_augmentations() → filtra y ordena las recomendaciones
  4. reentrenar()           → ejecuta TrainingPipeline con las augmentaciones elegidas
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from .augmentations import CATALOGO, describe_catalogue
from .prompts import prompt_recomendar_augmentaciones
from .training import TrainingPipeline


# ──────────────────────────────────────────────────────────────────────────────
# Función auxiliar: Día 1 — matriz de confusión → texto descriptivo
# ──────────────────────────────────────────────────────────────────────────────

def confusion_matrix_to_text(
    tp: int, fp: int, fn: int, tn: int,
    accuracy: float, precision: float, recall: float,
    region: str = "general",
) -> str:
    """Transforma una matriz de confusión y métricas en un párrafo descriptivo para el agente."""
    total = tp + fp + fn + tn
    tasa_fp = fp / (fp + tn + 1e-9)
    tasa_fn = fn / (fn + tp + 1e-9)

    problemas = []
    if recall < 0.65:
        problemas.append(
            f"recall bajo ({recall:.2f}): el modelo pierde muchos positivos reales "
            f"(FN={fn}, tasa_FN={tasa_fn:.1%})"
        )
    if precision < 0.65:
        problemas.append(
            f"precisión baja ({precision:.2f}): el modelo genera demasiadas falsas alarmas "
            f"(FP={fp}, tasa_FP={tasa_fp:.1%})"
        )
    if accuracy < 0.70:
        problemas.append(f"accuracy general baja ({accuracy:.2f})")
    if tasa_fp > 0.3:
        problemas.append(
            "alta tasa de falsos positivos: el modelo confunde imágenes incorrectas con correctas"
        )
    if tasa_fn > 0.3:
        problemas.append(
            "alta tasa de falsos negativos: el modelo no detecta imágenes incorrectamente posicionadas"
        )
    if not problemas:
        problemas.append("rendimiento aceptable, pero hay margen de mejora en generalización")

    descripcion = (
        f"Región anatómica: {region}. "
        f"Total muestras evaluadas: {total} "
        f"(TP={tp}, FP={fp}, FN={fn}, TN={tn}). "
        f"Métricas: accuracy={accuracy:.3f}, precision={precision:.3f}, recall={recall:.3f}. "
        "Problemas identificados: " + "; ".join(problemas) + "."
    )
    return descripcion


# ──────────────────────────────────────────────────────────────────────────────
# Clase principal
# ──────────────────────────────────────────────────────────────────────────────

class AgenteAugmentation:
    """Agente inteligente que cierra el ciclo análisis → recomendación → reentrenamiento."""

    def __init__(
        self,
        gemini_api_key: str,
        gemini_model: str = "gemini-2.5-flash",
        training_pipeline: "TrainingPipeline | None" = None,
        ciclo_actual: int = 0,
    ):
        self.api_key = gemini_api_key
        self.model_name = gemini_model
        self.pipeline = training_pipeline or TrainingPipeline(ciclo=ciclo_actual)
        self.historial: List[Dict[str, Any]] = []
        self._gemini_model = None  # inicialización perezosa

    # ── 1. analyze ────────────────────────────────────────────────────────────

    def analyze(
        self,
        confusion: Dict[str, int],
        metrics: Dict[str, float],
        region: str = "general",
    ) -> str:
        """Convierte la matriz de confusión + métricas en texto descriptivo."""
        texto = confusion_matrix_to_text(
            tp=confusion.get("tp", 0),
            fp=confusion.get("fp", 0),
            fn=confusion.get("fn", 0),
            tn=confusion.get("tn", 0),
            accuracy=metrics.get("accuracy", 0.0),
            precision=metrics.get("precision", 0.0),
            recall=metrics.get("recall", 0.0),
            region=region,
        )
        return texto

    # ── 2. recomendar ─────────────────────────────────────────────────────────

    def recomendar(self, analisis_texto: str) -> List[Dict[str, Any]]:
        """Llama a Gemini y devuelve la lista de augmentaciones recomendadas."""
        prompt = prompt_recomendar_augmentaciones(analisis_texto)
        raw = self._call_gemini(prompt)
        return self._parse_recomendaciones(raw)

    # ── 3. decide_augmentations ───────────────────────────────────────────────

    def decide_augmentations(
        self,
        recomendaciones: List[Dict[str, Any]],
        max_aug: int = 4,
    ) -> List[str]:
        """Filtra las recomendaciones: solo acepta nombres del catálogo, ordena por prioridad."""
        nombres_validos = []
        for rec in sorted(recomendaciones, key=lambda r: r.get("prioridad", 99)):
            nombre = rec.get("nombre", "")
            if nombre in CATALOGO and nombre not in nombres_validos:
                nombres_validos.append(nombre)
            if len(nombres_validos) >= max_aug:
                break

        # Si Gemini no devolvió nada útil, caemos en un set de augmentaciones seguro
        if not nombres_validos:
            nombres_validos = ["HorizontalFlip", "RandomBrightnessContrast", "Rotate", "Normalize"]
        return nombres_validos

    # ── 4. reentrenar ─────────────────────────────────────────────────────────

    def reentrenar(
        self,
        augmentations: List[str],
        epochs: int = 10,
    ) -> Dict[str, float]:
        """Ejecuta el pipeline de entrenamiento con las augmentaciones elegidas."""
        nuevas_metricas = self.pipeline.entrenar(augmentations, epochs=epochs)
        return nuevas_metricas

    # ── ciclo completo ────────────────────────────────────────────────────────

    def ciclo_completo(
        self,
        confusion: Dict[str, int],
        metrics: Dict[str, float],
        region: str = "general",
        epochs: int = 10,
    ) -> Dict[str, Any]:
        """Ejecuta el ciclo completo y devuelve un informe."""
        print(f"\n{'='*60}")
        print(f"  CICLO {len(self.historial) + 1} — Agente de Augmentación Inteligente")
        print(f"{'='*60}")

        # 1. Analizar
        print("→ [1/4] Analizando métricas...")
        analisis = self.analyze(confusion, metrics, region)
        print(f"   {analisis}")

        # 2. Recomendar
        print("→ [2/4] Consultando Gemini para recomendaciones...")
        if self.api_key:
            recomendaciones_raw = self.recomendar(analisis)
        else:
            print("   ⚠  Sin GEMINI_API_KEY — usando recomendaciones de fallback")
            recomendaciones_raw = self._fallback_recommendations(metrics)

        # 3. Decidir
        print("→ [3/4] Seleccionando augmentaciones...")
        augmentaciones = self.decide_augmentations(recomendaciones_raw)
        print(f"   Elegidas: {augmentaciones}")

        # 4. Reentrenar
        print(f"→ [4/4] Reentrenando ({epochs} epochs)...")
        nuevas_metricas = self.reentrenar(augmentaciones, epochs=epochs)

        mejoras = {
            k: round(nuevas_metricas.get(k, 0) - metrics.get(k, 0), 4)
            for k in ("accuracy", "precision", "recall")
        }
        print(f"   Métricas anteriores: {metrics}")
        print(f"   Métricas nuevas    : {nuevas_metricas}")
        print(f"   Mejoras            : {mejoras}")

        entrada = {
            "ciclo": len(self.historial) + 1,
            "metricas_antes": dict(metrics),
            "analisis": analisis,
            "recomendaciones_llm": recomendaciones_raw,
            "augmentaciones_elegidas": augmentaciones,
            "metricas_despues": nuevas_metricas,
            "mejoras": mejoras,
        }
        self.historial.append(entrada)
        return entrada

    # ── Gemini helpers ────────────────────────────────────────────────────────

    def _get_model(self):
        if self._gemini_model is None:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._gemini_model = genai.GenerativeModel(self.model_name)
        return self._gemini_model

    def _call_gemini(self, prompt: str) -> str:
        try:
            model = self._get_model()
            response = model.generate_content(
                prompt,
                generation_config={"temperature": 0.2, "max_output_tokens": 4096},
            )
            return (response.text or "").strip()
        except Exception as exc:
            print(f"   ⚠  Error Gemini: {exc}")
            return ""

    @staticmethod
    def _parse_recomendaciones(raw: str) -> List[Dict[str, Any]]:
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*", "", cleaned).strip().rstrip("`").strip()
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return []
        try:
            data = json.loads(match.group(0))
            return data.get("recomendaciones", [])
        except json.JSONDecodeError:
            return []

    @staticmethod
    def _fallback_recommendations(metrics: Dict[str, float]) -> List[Dict[str, Any]]:
        """Recomendaciones basadas en reglas cuando no hay API key."""
        recs = []
        if metrics.get("recall", 1.0) < 0.65:
            recs.append({"nombre": "HorizontalFlip", "razon": "Aumenta variedad de orientaciones", "prioridad": 1})
            recs.append({"nombre": "Rotate", "razon": "Mejora robustez ante rotación", "prioridad": 2})
        if metrics.get("precision", 1.0) < 0.65:
            recs.append({"nombre": "RandomBrightnessContrast", "razon": "Reduce FP por variación de exposición", "prioridad": 1})
            recs.append({"nombre": "GaussNoise", "razon": "Robustez ante ruido del detector", "prioridad": 3})
        if metrics.get("accuracy", 1.0) < 0.70:
            recs.append({"nombre": "Normalize", "razon": "Normalización mejora convergencia", "prioridad": 2})
            recs.append({"nombre": "CLAHE", "razon": "Mejora contraste local para mejor aprendizaje", "prioridad": 4})
        if not recs:
            recs = [
                {"nombre": "ElasticTransform", "razon": "Mejora generalización anatómica", "prioridad": 1},
                {"nombre": "ShiftScaleRotate", "razon": "Aumenta variedad posicional", "prioridad": 2},
            ]
        return recs
