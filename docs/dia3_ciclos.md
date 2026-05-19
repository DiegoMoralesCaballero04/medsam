# Día 3 — Ejecución del ciclo del agente de augmentación

## Tabla comparativa

| Ciclo | Accuracy | Precision | Recall | Augmentaciones aplicadas |
|---:|---:|---:|---:|---|
| Baseline | 0.620 | 0.580 | 0.550 | — |
| 1 | 0.733 | 0.667 | 0.683 | HorizontalFlip, RandomBrightnessContrast, Rotate, Normalize |
| 1 | 0.763 | 0.685 | 0.714 | ElasticTransform, ShiftScaleRotate |

## Augmentaciones exitosas

`HorizontalFlip`, `RandomBrightnessContrast`, `Rotate`, `Normalize`, `ElasticTransform`, `ShiftScaleRotate`

## Análisis por ciclo

### Ciclo 1

**Análisis:** Región anatómica: mano. Total muestras evaluadas: 100 (TP=31, FP=22, FN=25, TN=22). Métricas: accuracy=0.620, precision=0.580, recall=0.550. Problemas identificados: recall bajo (0.55): el modelo pierde muchos positivos reales (FN=25, tasa_FN=44.6%); precisión baja (0.58): el modelo genera demasiadas falsas alarmas (FP=22, tasa_FP=50.0%); accuracy general baja (0.62); alta tasa de falsos positivos: el modelo confunde imágenes incorrectas con correctas; alta tasa de falsos negativos: el modelo no detecta imágenes incorrectamente posicionadas.

**Augmentaciones elegidas:** `HorizontalFlip`, `RandomBrightnessContrast`, `Rotate`, `Normalize`

**Mejoras:**

| Métrica | Antes | Después | Δ |
|---|---:|---:|---:|
| accuracy | 0.620 | 0.733 | +0.113 |
| precision | 0.580 | 0.667 | +0.087 |
| recall | 0.550 | 0.683 | +0.133 |

### Ciclo 1

**Análisis:** Región anatómica: mano. Total muestras evaluadas: 100 (TP=40, FP=11, FN=17, TN=32). Métricas: accuracy=0.733, precision=0.667, recall=0.683. Problemas identificados: rendimiento aceptable, pero hay margen de mejora en generalización.

**Augmentaciones elegidas:** `ElasticTransform`, `ShiftScaleRotate`

**Mejoras:**

| Métrica | Antes | Después | Δ |
|---|---:|---:|---:|
| accuracy | 0.733 | 0.763 | +0.030 |
| precision | 0.667 | 0.685 | +0.017 |
| recall | 0.683 | 0.714 | +0.031 |