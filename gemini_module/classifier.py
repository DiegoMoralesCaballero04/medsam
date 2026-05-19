"""Clasificador zero-shot con Gemini multimodal."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict

import google.generativeai as genai
from PIL import Image


class GeminiClassifier:
    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash"):
        if not api_key:
            raise ValueError("Falta la GEMINI_API_KEY")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)

    def classify(self, image_path: Path, prompt: str) -> Dict[str, Any]:
        """Devuelve {'label': bool, 'confidence': float|None, 'raw': str}."""
        img = Image.open(image_path).convert("RGB")
        response = self.model.generate_content(
            [prompt, img],
            generation_config={"temperature": 0.0, "max_output_tokens": 256},
        )
        raw = (response.text or "").strip()
        parsed = self._parse_json(raw)
        return {
            "raw": raw,
            "label": bool(parsed.get("posicion_correcta", False)),
            "confidence": parsed.get("confianza"),
            "explicacion": parsed.get("explicacion", ""),
        }

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        """Recorta posibles cercos markdown (```json ... ```) y parsea."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*", "", cleaned).strip()
            cleaned = cleaned.rstrip("`").strip()
        # Por si Gemini mete prosa antes del JSON
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
