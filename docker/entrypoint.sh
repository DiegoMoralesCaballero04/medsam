#!/usr/bin/env bash
# Punto de entrada del contenedor `web`.
# 1) Espera a que Postgres acepte conexiones.
# 2) Ejecuta migraciones y collectstatic.
# 3) Lanza el comando recibido (gunicorn por defecto).
set -euo pipefail

DB_HOST="${POSTGRES_HOST:-db}"
DB_PORT="${POSTGRES_PORT:-5432}"

echo "→ Esperando Postgres en ${DB_HOST}:${DB_PORT} …"
python - <<'PY'
import os, socket, time, sys
host = os.environ.get("POSTGRES_HOST", "db")
port = int(os.environ.get("POSTGRES_PORT", "5432"))
deadline = time.time() + 60
while time.time() < deadline:
    try:
        with socket.create_connection((host, port), timeout=2):
            print(f"   ✓ Postgres responde en {host}:{port}")
            sys.exit(0)
    except OSError:
        time.sleep(1)
print(f"   ✗ Timeout esperando Postgres en {host}:{port}", file=sys.stderr)
sys.exit(1)
PY

echo "→ Generando migraciones pendientes (si las hay) …"
python manage.py makemigrations radiografias --noinput

echo "→ Aplicando migraciones …"
python manage.py migrate --noinput

echo "→ Recopilando estáticos …"
python manage.py collectstatic --noinput || true

# Si pasas CREATE_SUPERUSER=1 + DJANGO_SUPERUSER_* en .env, se crea al vuelo.
if [[ "${CREATE_SUPERUSER:-0}" == "1" ]]; then
    echo "→ Asegurando superusuario …"
    python manage.py createsuperuser --noinput || true
fi

echo "→ Arrancando: $*"
exec "$@"
