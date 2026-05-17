"""Prompts zero-shot para Gemini sobre radiografías."""

PROMPT_BASE = (
    "Eres un asistente experto en interpretación de radiografías simples. "
    "Te paso una imagen y debes responder en JSON estricto, sin texto adicional, "
    "con esta forma exacta:\n"
    '{{"posicion_correcta": true|false, "confianza": 0.0-1.0, "explicacion": "..."}}\n'
    "Criterio: {criterio}\n"
    "Devuelve solo el JSON."
)

CRITERIOS = {
    "mano": "¿Es una radiografía de mano en proyección frontal (PA) correctamente posicionada, "
             "con los cinco dedos visibles, separados y no rotados, y la palma plana?",
    "pie": "¿Es una radiografía de pie en proyección dorsoplantar correctamente posicionada, "
            "sin rotación lateral y con todos los metatarsianos visibles?",
    "torax": "¿Es una radiografía de tórax PA correctamente posicionada, con los omóplatos fuera "
              "de los campos pulmonares y sin rotación (clavículas simétricas respecto a la columna)?",
}


def prompt_posicion(region: str) -> str:
    criterio = CRITERIOS.get(region, CRITERIOS["mano"])
    return PROMPT_BASE.format(criterio=criterio)
