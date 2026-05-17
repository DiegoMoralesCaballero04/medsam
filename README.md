# Proyecto Grupo 4 — MedSAM + Gemini API

Encadenamiento de tres IAs para analizar radiografías:

1. **MedSAM** — segmenta la región anatómica (mano, pie, tórax) a partir de bounding boxes o puntos.
2. **Gemini API (multimodal)** — clasifica zero-shot si la radiografía está correctamente posicionada (p. ej. *mano frontal*).
3. **CNNs entrenadas (Grupos 2 y 3)** — referencia supervisada con la que comparamos a Gemini zero-shot.

El proyecto está montado como una aplicación **Django** que:

- Permite subir radiografías y lanzar la segmentación con MedSAM.
- Llama a la API de Gemini con la imagen + el prompt zero-shot.
- Calcula y muestra métricas (accuracy, precision, recall) contra las etiquetas reales.
- Sirve los resultados, casos de fallo y el informe técnico comparativo.

## Estructura del repo

```
final/
├── manage.py
├── proyecto_radiografias/         # Configuración Django
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── radiografias/                  # App Django principal
│   ├── models.py
│   ├── views.py
│   ├── urls.py
│   ├── forms.py
│   ├── admin.py
│   └── templates/radiografias/
├── medsam_module/                 # Wrapper sobre MedSAM
│   ├── segmentation.py
│   └── utils.py
├── gemini_module/                 # Wrapper sobre Gemini API
│   ├── classifier.py
│   └── prompts.py
├── scripts/                       # Tareas día a día (CLI)
│   ├── dia1_setup.py
│   ├── dia2_segmentation.py
│   ├── dia3_classification.py
│   └── dia4_comparison.py
├── docs/
│   ├── informe_tecnico.md         # Entrega Día 4: comparativa MedSAM+Gemini vs CNNs
│   ├── publicacion_web.md         # Borrador artículo divulgativo
│   └── medsam_arquitectura.md     # Notas Día 1 sobre arquitectura
├── data/
│   ├── raw/                       # Radiografías originales (no versionar)
│   ├── masks/                     # Máscaras generadas por MedSAM
│   ├── labels.csv                 # Etiquetas reales (ground truth)
│   └── predictions_gemini.csv     # Salida del clasificador zero-shot
├── environment.yml                # Entorno conda (Día 1)
├── requirements.txt
└── README.md
```

## Puesta en marcha rápida — Docker (recomendado)

```bash
# 1) Configura tus variables
cp .env.example .env
# edita .env (al menos: DJANGO_SECRET_KEY, POSTGRES_PASSWORD, GEMINI_API_KEY)

# 2) Coloca los pesos de MedSAM en ./checkpoints/medsam_vit_b.pth
#    (descarga desde https://github.com/bowang-lab/MedSAM)

# 3) Arranca los contenedores
docker compose up --build

# Web disponible en http://localhost:25000
# Admin en http://localhost:25000/admin (admin/admin1234 por defecto)
```

### Lanzar los scripts día a día dentro del contenedor

```bash
docker compose exec web python scripts/dia1_setup.py
docker compose exec web python scripts/dia2_segmentation.py
docker compose exec web python scripts/dia3_classification.py
docker compose exec web python scripts/dia4_comparison.py
```

### Alternativa local (sin Docker)

```bash
conda env create -f environment.yml
conda activate radiografias
python manage.py migrate
python manage.py runserver
```

## Variables de entorno

| Variable | Uso |
|---|---|
| `GEMINI_API_KEY` | Clave de la Google Gemini API. |
| `MEDSAM_CHECKPOINT` | Ruta al `.pth` de MedSAM (por defecto `checkpoints/medsam_vit_b.pth`). |
| `DJANGO_SECRET_KEY` | Secret de Django (cambiar en producción). |

## Entregables del proyecto

- **Día 1:** `docs/medsam_arquitectura.md` y log de la primera segmentación en `data/masks/_dia1_demo.png`.
- **Día 2:** Máscaras en `data/masks/` + tabla de casos de fallo en `docs/informe_tecnico.md`.
- **Día 3:** `data/predictions_gemini.csv` + métricas zero-shot.
- **Día 4:** `docs/informe_tecnico.md` y `docs/publicacion_web.md`.
