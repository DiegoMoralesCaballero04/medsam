# syntax=docker/dockerfile:1.6
FROM python:3.10-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DJANGO_SETTINGS_MODULE=proyecto_radiografias.settings

WORKDIR /app

# Dependencias del sistema:
#   - libgl1, libglib2.0-0 → OpenCV / Pillow
#   - git → pip puede tirar de GitHub para MedSAM
#   - build-essential → wheels que se compilen
#   - libpq-dev → cliente Postgres (psycopg2)
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        libgl1 \
        libglib2.0-0 \
        libpq-dev \
        curl \
 && rm -rf /var/lib/apt/lists/*

# PyTorch CPU (más ligero que la rueda CUDA y suficiente para inferencia).
# Si tienes GPU NVIDIA en el host, cambia esta línea por las wheels CUDA y añade
# `runtime: nvidia` al servicio en docker-compose.yml.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.1.2+cpu torchvision==0.16.2+cpu

COPY requirements.docker.txt /tmp/requirements.docker.txt
RUN pip install -r /tmp/requirements.docker.txt
# MedSAM se usa vía `transformers.SamModel` con los pesos `wanglab/medsam-vit-base`,
# por lo que ya no hace falta clonar el repo original de MedSAM.

# Código de la aplicación
COPY . /app

# Asegura permisos de ejecución en el entrypoint y crea carpetas de volúmenes
RUN chmod +x /app/docker/entrypoint.sh \
 && mkdir -p /app/data/raw /app/data/masks /app/checkpoints /app/media

EXPOSE 8000

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["gunicorn", "proyecto_radiografias.wsgi:application", "--bind", "0.0.0.0:8000", "--workers", "2", "--timeout", "300"]
