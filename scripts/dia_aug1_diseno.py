"""Día 1 — Diseño del agente de augmentación.

Tareas automatizadas:
  1. Verifica que albumentations está instalado y muestra su versión.
  2. Imprime el catálogo completo de augmentaciones con sus descripciones.
  3. Demuestra la función confusion_matrix_to_text con un ejemplo.
  4. Escribe el catálogo como Markdown en docs/augmentation_catalogue.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verificar_dependencias() -> None:
    print("→ Verificando dependencias…")
    try:
        import albumentations as A
        print(f"   ✓ albumentations {A.__version__}")
    except ImportError as exc:
        print(f"   ✗ albumentations no disponible: {exc}")
        print("     Instala con: pip install albumentations")
        raise

    try:
        import google.generativeai
        print("   ✓ google-generativeai")
    except ImportError:
        print("   ⚠  google-generativeai no instalado (opcional para este script)")


def mostrar_catalogo() -> None:
    from augmentation_agent.augmentations import CATALOGO, describe_catalogue

    print("\n→ Catálogo de augmentaciones (Albumentations):\n")
    print(describe_catalogue())
    print(f"\n   Total: {len(CATALOGO)} augmentaciones catalogadas.")


def demo_confusion_to_text() -> None:
    from augmentation_agent.agent import confusion_matrix_to_text

    print("\n→ Ejemplo: matriz de confusión → texto descriptivo")
    texto = confusion_matrix_to_text(
        tp=30, fp=15, fn=20, tn=35,
        accuracy=0.65, precision=0.67, recall=0.60,
        region="mano",
    )
    print(f"   {texto}")


def generar_markdown_catalogo(out_path: Path) -> None:
    from augmentation_agent.augmentations import CATALOGO

    lines = [
        "# Catálogo de Augmentaciones — Agente Inteligente",
        "",
        "| Augmentación | Descripción | Corrige | Errores típicos |",
        "|---|---|---|---|",
    ]
    for nombre, info in CATALOGO.items():
        errores = ", ".join(info["errores_tipicos"])
        lines.append(
            f"| `{nombre}` | {info['description']} | {info['corrige']} | {errores} |"
        )
    lines += [
        "",
        "## Lógica de decisión del agente",
        "",
        "1. **analyze()** — Lee la matriz de confusión y las métricas (accuracy, precision, recall)",
        "   y genera un texto descriptivo con los problemas identificados.",
        "2. **recomendar()** — Envía ese texto a Gemini con el catálogo de augmentaciones disponibles",
        "   y pide una respuesta JSON con las 3-5 más relevantes.",
        "3. **decide_augmentations()** — Filtra las recomendaciones del LLM, valida que existan en",
        "   el catálogo y las ordena por prioridad.",
        "4. **reentrenar()** — Pasa la lista final al TrainingPipeline, que aplica las",
        "   transformaciones de Albumentations durante el fine-tuning de la CNN.",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n   ✓ Catálogo escrito en {out_path}")


def main() -> None:
    verificar_dependencias()
    mostrar_catalogo()
    demo_confusion_to_text()
    generar_markdown_catalogo(ROOT / "docs" / "augmentation_catalogue.md")
    print("\n✅ Día 1 (augmentación) completado.")


if __name__ == "__main__":
    main()
