# Cómo encadenamos tres IAs para analizar una radiografía

*Una historia corta sobre MedSAM, Gemini y nuestras propias CNNs — y cuál ganó.*

---

Cuando empezamos el proyecto final del curso, nos pusieron delante una pregunta
incómodamente moderna: *¿necesitas todavía entrenar tu propio modelo para
analizar imágenes médicas, o ya basta con encadenar modelos fundacionales?*

Como Grupo 4 nos tocó la rama "sin entrenamiento": cogimos **MedSAM** para
segmentar la radiografía y **Gemini API** para clasificarla en *zero-shot*. Los
Grupos 2 y 3, mientras tanto, entrenaban CNNs clásicas como referencia. Cuatro
días de plazo. Esto es lo que aprendimos.

## Día 1 — Conociendo a MedSAM

MedSAM es el *Segment Anything Model* de Meta, pero con sus pesos finetuneados
sobre un millón y medio de imágenes médicas. Le pasas una imagen y un *bounding
box* alrededor de lo que te interesa, y te devuelve una máscara muy limpia.

Lo cargamos con el checkpoint oficial (`medsam_vit_b.pth`), le dimos una
radiografía de mano y, sin ajustar nada, nos devolvió la silueta de la mano
recortada del fondo. Punto a favor.

## Día 2 — Segmentando 100 radiografías

La pregunta práctica era: *¿cómo le decimos a MedSAM dónde mirar sin anotar
nada manualmente?* Nuestra heurística fue calcular un bounding box a partir
del percentil 50 de intensidad de la imagen. Funcionó bien en mano y pie,
pero en tórax se tragaba a veces el rótulo del aparato. Para tórax conviene
o bien dibujar el bbox a mano o bien encadenar un detector previo.

> Tip: con CPU, MedSAM tarda unos segundos por imagen. Vale la pena cargarlo
> una sola vez (singleton) y procesar el batch entero.

## Día 3 — Gemini, decisiones en lenguaje natural

A Gemini le mandamos la imagen + un prompt zero-shot pidiendo JSON estricto
con un booleano (*posición correcta sí/no*), una confianza y una explicación
breve. La gracia del enfoque multimodal es que el modelo no necesita ver
nuestro dataset; razona sobre lo que ve.

```python
classifier.classify(img_path, prompt_posicion("mano"))
# → {"label": True, "confidence": 0.87, "explicacion": "Mano PA con dedos separados…"}
```

Sobre nuestras 100 radiografías sacamos accuracy, precision y recall contra
las etiquetas reales del dataset.

## Día 4 — La comparativa

Cuando juntamos nuestros números con los de los Grupos 2 y 3 salieron tres
conclusiones:

1. **CNN entrenada gana cuando hay datos.** En las regiones donde los Grupos 2
   y 3 habían entrenado con muchos ejemplos, su accuracy supera a Gemini.
2. **Gemini gana en time-to-first-result.** Sin etiquetar nada, sin entrenar
   nada, ya tenemos un baseline decente y, sobre todo, explicaciones legibles.
3. **MedSAM no compite, complementa.** No es un clasificador: es la capa que
   "limpia" la imagen para los otros dos.

## ¿Y entonces, sustituyen los foundation models a los modelos a medida?

Hoy no. Hoy te ahorran el primer mes de proyecto. Cuando tu negocio depende
de unos puntos de precisión, sigue valiendo la pena entrenar. Pero cuando lo
que necesitas es algo razonable *mañana*, encadenar MedSAM + Gemini te deja
muy cerca, casi gratis.

---

*Código del proyecto disponible en este repositorio. Si vas a reproducirlo,
recuerda exportar tu `GEMINI_API_KEY` antes de lanzar el Día 3.*
