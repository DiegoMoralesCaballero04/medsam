# Informe Técnico — Agente de Augmentación Inteligente

**Grupo 4 · Proyecto MedSAM + Gemini**

## Objetivo

Construir un agente autónomo que analice las métricas del clasificador de radiografías,
decida qué transformaciones de data augmentation aplicar para corregir sus debilidades
y reentrane el modelo automáticamente.

## Arquitectura del agente

```
Métricas + Matriz de Confusión
        ↓
   analyze()  ←─── confusion_matrix_to_text()
        ↓
  recomendar() ──→ Gemini API (prompt con catálogo Albumentations)
        ↓
decide_augmentations()  (filtra por catálogo, ordena por prioridad)
        ↓
  reentrenar() ──→ TrainingPipeline (Albumentations + CNN fine-tuning)
        ↓
  Nuevas métricas → siguiente ciclo
```

## Catálogo de augmentaciones

Ver `docs/augmentation_catalogue.md` para el catálogo completo.

## Resultados experimentales

**Métricas baseline:** accuracy=0.62, precision=0.58, recall=0.55

### Evolución por ciclo

**Ciclo 1**

- Augmentaciones: `HorizontalFlip`, `RandomBrightnessContrast`, `Rotate`, `Normalize`
- accuracy: 0.620 → 0.733
- precision: 0.580 → 0.667
- recall: 0.550 → 0.683

**Ciclo 1**

- Augmentaciones: `ElasticTransform`, `ShiftScaleRotate`
- accuracy: 0.733 → 0.763
- precision: 0.667 → 0.685
- recall: 0.683 → 0.714

## Conclusiones

- El agente logra cerrar el ciclo análisis → recomendación → reentrenamiento sin
  intervención humana.
- Las augmentaciones más impactantes fueron: `HorizontalFlip`, `RandomBrightnessContrast`, `Rotate`, `Normalize`, `ElasticTransform`, `ShiftScaleRotate`
- El uso de un LLM (Gemini) como capa de razonamiento permite adaptar las
  recomendaciones al contexto específico de la región anatómica y el tipo de error.
- Limitación principal: el pipeline de reentrenamiento actual es una simulación;
  en producción se conectaría a un entrenador real con GPU.

## Referencias

- Albumentations: https://albumentations.ai/
- Gemini API: https://ai.google.dev/
- MedSAM: https://github.com/bowang-lab/MedSAM