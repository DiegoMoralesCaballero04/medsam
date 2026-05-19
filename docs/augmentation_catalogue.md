# Catálogo de Augmentaciones — Agente Inteligente

| Augmentación | Descripción | Corrige | Errores típicos |
|---|---|---|---|
| `HorizontalFlip` | Volteo horizontal de la imagen. | Sesgo de lateralidad: el modelo aprende a reconocer solo manos/pies izquierdos. | alta_tasa_FN_en_imagen_derecha, desequilibrio_orientacion |
| `VerticalFlip` | Volteo vertical de la imagen. | Sesgo de orientación superior/inferior (útil en tórax invertido). | confusion_sup_inf, torax_invertido_FP |
| `Rotate` | Rotación aleatoria ±N grados. | Sensibilidad a la rotación leve del paciente durante la toma. | alta_FP_imagen_rotada, baja_recall_rotacion |
| `ShiftScaleRotate` | Desplazamiento + escala + rotación simultáneos. | Variabilidad de posición y tamaño de la región anatómica en la placa. | FP_periferia, baja_precision_escala |
| `RandomBrightnessContrast` | Variación aleatoria de brillo y contraste. | Variabilidad de exposición entre diferentes equipos de rayos X. | FN_imagen_sobreexpuesta, FN_imagen_subexpuesta |
| `RandomGamma` | Corrección gamma aleatoria. | Diferencias de calibración de detector entre hospitales. | baja_accuracy_hospitales_distintos |
| `CLAHE` | Ecualización adaptativa local del histograma. | Imágenes con bajo contraste local que ocultan detalles anatómicos. | FN_imagen_bajo_contraste, baja_recall_estructuras_finas |
| `GaussianBlur` | Desenfoque gaussiano. | Sobreajuste a texturas de alta frecuencia irrelevantes. | overfitting_textura, alta_varianza_prediccion |
| `GaussNoise` | Ruido gaussiano aditivo. | Robustez ante el ruido del detector (especialmente en dosis bajas). | FP_artefacto_ruido, baja_precision_equipo_antiguo |
| `MotionBlur` | Desenfoque de movimiento. | Artefactos de movimiento del paciente durante la exposición. | FN_imagen_movida, baja_recall_paciente_pediatrico |
| `ElasticTransform` | Transformación elástica (deformación suave no rígida). | Variabilidad anatómica natural entre pacientes. | baja_generalizacion_morfologia, FN_anatomia_atipica |
| `GridDistortion` | Distorsión de cuadrícula. | Distorsión del borde del detector o del chasis de la placa. | FP_borde_distorsionado |
| `RandomCrop` | Recorte aleatorio de la imagen. | Dependencia del encuadre exacto de la radiografía. | FP_encuadre_incorrecto, baja_accuracy_colimacion_variable |
| `CenterCrop` | Recorte centrado. | Énfasis en la región central donde suele estar la zona anatómica. | FP_bordes_irrelevantes |
| `Normalize` | Normalización de media y desviación estándar. | Divergencia de distribución entre datasets de entrenamiento y producción. | degradacion_produccion, baja_accuracy_transfer |

## Lógica de decisión del agente

1. **analyze()** — Lee la matriz de confusión y las métricas (accuracy, precision, recall)
   y genera un texto descriptivo con los problemas identificados.
2. **recomendar()** — Envía ese texto a Gemini con el catálogo de augmentaciones disponibles
   y pide una respuesta JSON con las 3-5 más relevantes.
3. **decide_augmentations()** — Filtra las recomendaciones del LLM, valida que existan en
   el catálogo y las ordena por prioridad.
4. **reentrenar()** — Pasa la lista final al TrainingPipeline, que aplica las
   transformaciones de Albumentations durante el fine-tuning de la CNN.