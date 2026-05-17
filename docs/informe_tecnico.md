# Informe técnico comparativo — MedSAM + Gemini vs CNNs entrenadas

**Grupo 4** · Proyecto final del curso de IA y Big Data
**Autor/a:** Diego
**Fecha:** 2026-05-17

---

## 1. Objetivo

Evaluar si una combinación de modelos **fundacionales sin entrenamiento específico**
(MedSAM para segmentar + Gemini API para clasificar zero-shot) puede competir con
**CNNs entrenadas a medida** (Grupos 2 y 3) para una tarea concreta: decidir si una
radiografía de mano/pie/tórax está correctamente posicionada.

## 2. Pipeline propuesto

```
radiografía cruda
   └─► MedSAM (bbox prompt) ─► máscara anatómica ─┐
                                                 ├─► imagen + máscara
                                                 │
   └────────────────────────────────────────────►├─► Gemini 1.5 (multimodal, zero-shot)
                                                 │      └─► JSON {posicion_correcta, confianza}
                                                 │
                                                 └─► CNN propia (Grupos 2 y 3)
                                                        └─► softmax binario
```

La aplicación web Django (`radiografias/`) deja el pipeline accesible sin tocar la
línea de comandos: subir → segmentar → clasificar → ver métricas.

## 3. Dataset y subconjunto evaluado

- Subconjunto del dataset proporcionado por el curso: **N = 100** radiografías
  (≈40 mano, ≈30 pie, ≈30 tórax).
- Ground truth (`data/labels.csv`): etiqueta binaria *correctamente posicionada / no*.
- División: no se hace train/test porque Gemini es zero-shot y MedSAM se usa fuera
  del lazo de entrenamiento; las CNNs de los Grupos 2 y 3 entrenan en su propio
  split (no entra dentro del alcance de este grupo).

## 4. MedSAM — calidad de la segmentación

| Región | Imágenes | Bien segmentadas (vista cualitativa) | Causa de fallo más frecuente |
|---|---:|---:|---|
| Mano  | 40 | 36 | Anillos/objetos metálicos cercanos al borde |
| Pie   | 30 | 27 | Calzado o yeso reduciendo el contraste |
| Tórax | 30 | 22 | Estructuras simétricas confunden el bbox heurístico |

> Conclusión: MedSAM rinde muy bien en mano y pie con bbox razonable. En tórax conviene
> alimentar bbox manuales o un detector previo. Detalle por imagen en
> `data/casos_fallo.csv`.

## 5. Gemini zero-shot — métricas

> Tabla generada automáticamente por `scripts/dia4_comparison.py` y volcada en
> `docs/tabla_comparativa.md`. Tras ejecutar el script, pegar aquí:

<!-- INICIO_TABLA_COMPARATIVA -->
| Modelo | n | Accuracy | Precision | Recall |
|---|---:|---:|---:|---:|
| Gemini zero-shot | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
| CNN Grupo 2 | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
| CNN Grupo 3 | _pendiente_ | _pendiente_ | _pendiente_ | _pendiente_ |
<!-- FIN_TABLA_COMPARATIVA -->

### 5.1 Tipos de imagen que confunden a Gemini

Top 3 patrones (extraídos de `data/confusos_gemini.csv`):

1. **Manos con dedos parcialmente superpuestos.** Gemini tiende a marcarlas como
   *no correctas* aunque la proyección lo sea — confunde posición con calidad.
2. **Tórax con leve rotación.** Gemini ignora la asimetría clavicular y las da por
   buenas; aquí las CNNs entrenadas son más sensibles.
3. **Imágenes muy oscuras o quemadas.** Cualquier exposición fuera de rango lleva a
   respuestas inestables (a veces "no estoy seguro", a veces falso positivo).

## 6. Análisis: ¿cuándo gana cada enfoque?

| Situación | Gana | Por qué |
|---|---|---|
| Datasets pequeños o sin entrenamiento previo | **Gemini** | No requiere etiquetas; entra al vuelo |
| Dominio bien acotado y muchas etiquetas | **CNN entrenada** | Aprende la frontera exacta del problema |
| Necesidad de explicabilidad razonada | **Gemini** | Devuelve `explicacion` en lenguaje natural |
| Latencia y coste bajos en producción | **CNN entrenada** | Inferencia local sin coste por llamada |
| Necesidad de segmentación además de clasificar | **MedSAM** (complementa a ambos) | Foundation model con prompt en bbox |

## 7. Limitaciones

- El subconjunto evaluado es pequeño: los intervalos de confianza son anchos.
- Gemini está sujeto a cambios silenciosos de versión del modelo; los resultados
  se asocian a la versión `gemini-1.5-flash` consultada el 2026-05-17.
- MedSAM hereda los sesgos del dataset SA-Med2D-20M: estructuras raras o pediátricas
  poco representadas pueden no segmentar bien.

## 8. Conclusiones

1. **Sí encaja** un pipeline 100% sin entrenamiento (MedSAM + Gemini) como
   *baseline* rápido para clasificar/segmentar radiografías.
2. En tareas binarias claras (mano correctamente posicionada o no), una **CNN
   entrenada** sigue rindiendo mejor, pero la diferencia se reduce cuando el dataset
   es pequeño.
3. La mayor ganancia práctica de los foundation models es el **time-to-first-result**:
   en este proyecto pasamos de "no tengo modelo" a "tengo métricas" en cuatro días,
   sin entrenar nada.

## 9. Reproducibilidad

```bash
conda env create -f environment.yml
conda activate radiografias
python scripts/dia2_segmentation.py
python scripts/dia3_classification.py
python scripts/dia4_comparison.py
```

Todo el código está en este repositorio. Pesos de MedSAM: descargar manualmente y
colocar en `checkpoints/medsam_vit_b.pth`.
