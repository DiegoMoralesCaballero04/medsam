# Día 1 — Notas sobre la arquitectura de MedSAM

## ¿Qué es MedSAM?

MedSAM (Ma et al., *Nature Communications*, 2024) es un **fine-tuning** del *Segment
Anything Model* de Meta AI sobre ~1.5 millones de pares (imagen médica, máscara)
abarcando 10 modalidades (RX, TAC, RM, dermatoscopía, etc.). El objetivo es disponer de
un segmentador "fundacional" que generalice a estructuras anatómicas no vistas
durante el entrenamiento, sin necesidad de reentrenar para cada nueva tarea.

## Componentes

MedSAM hereda la arquitectura de tres bloques de SAM:

1. **Image encoder** — un Vision Transformer (ViT-B en el checkpoint estándar) que
   produce un *image embedding* de 256×64×64. Es el módulo más caro y es el único
   que se actualiza durante el fine-tuning de MedSAM.
2. **Prompt encoder** — convierte prompts geométricos (puntos, bounding boxes,
   máscaras de baja resolución) en embeddings *sparse* y *dense*. Permanece
   prácticamente congelado.
3. **Mask decoder** — un Transformer ligero que cruza el embedding de la imagen con
   los prompts y devuelve una máscara binaria.

## Diferencias clave respecto a SAM

| Aspecto | SAM | MedSAM |
|---|---|---|
| Datos de entrenamiento | 11M imágenes naturales | 1.5M imágenes médicas anotadas |
| Modalidades | Foto natural | RX, TAC, RM, dermato., endoscopia, fondo de ojo, US, OCT, microscopía |
| Tipos de prompt admitidos | Puntos, bbox, máscara, texto (experimental) | Recomendado **bbox**; puntos funcionan peor en imagen médica |
| `multimask_output` | Devuelve 3 máscaras candidatas | Devuelve 1 máscara final |
| Normalización | Igual que ImageNet (mean/std) | Normalización por percentiles 0.5/99.5 → robusta a RX con histogramas extremos |
| Salida | Máscara de objeto | Máscara de **estructura anatómica** (más limpio en imagen médica) |

## Estrategia de prompting recomendada para radiografías

Los autores observan que en imagen médica los **bounding boxes** son significativamente
más fiables que los puntos: encapsulan el objeto y reducen la ambigüedad ("¿quieres
el hueso, el músculo o el fondo?"). En este proyecto seguimos esa recomendación:

- Si tenemos `bboxes.csv`, lo usamos tal cual.
- Si no, calculamos un bbox heurístico a partir del percentil 50 de intensidad
  (ver `scripts/dia2_segmentation.py`). Es ruidoso pero suficiente en mano y pie.

## Resultado de la prueba inicial

Imagen de prueba: `data/raw/ejemplo.png` (radiografía de mano).
Máscara generada: `data/masks/_dia1_demo.png`.
Observación: MedSAM segmenta correctamente la silueta de la mano completa cuando se
le da un bbox que la encierra; cuando se le pasa la imagen entera como bbox tiende a
incluir el rótulo radiológico.

> Acción para el Día 2: refinar el prompt con bboxes manuales para una decena de
> radiografías y comparar contra el bbox heurístico.
