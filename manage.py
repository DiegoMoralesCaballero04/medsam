#!/usr/bin/env python
"""Punto de entrada de Django."""
import os
import sys


def main():
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "proyecto_radiografias.settings")
    try:
        from django.core.management import execute_from_command_line
    except ImportError as exc:
        raise ImportError(
            "No se ha podido importar Django. ¿Has activado el entorno conda 'radiografias'?"
        ) from exc
    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
