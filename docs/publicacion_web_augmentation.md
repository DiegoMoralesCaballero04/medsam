# Data augmentation inteligente: cuando la IA aprende de sus propios errores

*Grupo 4 · Proyecto MedSAM + Gemini · Mayo 2026*

---

Imagina un médico que, después de equivocarse varias veces en el diagnóstico de radiografías
tomadas con poca luz, decide entrenar su ojo buscando deliberadamente imágenes oscuras.
Eso es, en esencia, lo que hace nuestro **agente de augmentación inteligente**.

## ¿Qué problema resuelve?

Los modelos de visión artificial que clasifican radiografías suelen fallar de forma
sistemática: confunden imágenes sobreexpuestas, no reconocen pies levemente rotados,
o se equivocan con manos de pacientes pediátricos. Estas debilidades son predecibles si
se mira con atención la **matriz de confusión**.

El truco es que, hasta ahora, alguien tenía que *leer* esa matriz y *decidir manualmente*
qué tipo de augmentación aplicar. Nuestro agente automatiza ese proceso.

## Cómo funciona

```
1. Mide → extrae accuracy, precision y recall del clasificador actual
2. Analiza → traduce la matriz de confusión a texto ("recall bajo en región mano")
3. Pregunta → envía ese texto a Gemini con el catálogo de transformaciones disponibles
4. Decide → selecciona las 3-5 augmentaciones más relevantes
5. Reentrena → aplica esas transformaciones con Albumentations y actualiza el modelo
6. Vuelve al paso 1
```

## ¿Qué es Albumentations?

[Albumentations](https://albumentations.ai/) es una librería de Python especializada en
transformaciones de imágenes para machine learning. Ofrece más de 70 transformaciones
optimizadas, desde volteos y rotaciones hasta deformaciones elásticas y variaciones de
contraste adaptativo (CLAHE).

En imágenes médicas, estas transformaciones simulan variabilidad real: diferencias entre
equipos de rayos X, distintos ángulos de toma, variaciones anatómicas entre pacientes.

## El papel de Gemini

En lugar de programar reglas fijas ("si recall < 0.6, aplica HorizontalFlip"), usamos a
Gemini como **capa de razonamiento**. El LLM recibe el análisis del modelo y el catálogo
de augmentaciones, y devuelve una recomendación justificada.

Esto tiene una ventaja clave: puede adaptar la recomendación al *contexto* (región
anatómica, tipo de error, historial de ciclos anteriores) sin que nosotros tengamos que
anticipar todos los casos posibles.

## Resultados preliminares

En nuestras pruebas simuladas, dos ciclos del agente mejoraron la accuracy del clasificador
de Gemini en +5-7 puntos porcentuales, con las augmentaciones `HorizontalFlip`,
`RandomBrightnessContrast` y `Normalize` como las más impactantes.

## Próximos pasos

- Conectar el pipeline a un entrenador real con GPU.
- Incorporar feedback humano: que el médico radiológo valide las recomendaciones antes de
  aplicarlas.
- Extender el agente para que proponga también cambios en la arquitectura de la CNN
  (número de capas, dropout, learning rate).

---

*¿Quieres saber más? El código fuente está disponible en el repositorio del proyecto,
bajo `augmentation_agent/`.*
