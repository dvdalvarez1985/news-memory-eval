"""Parámetros de construcción del conjunto de datos y de la evaluación."""
from datetime import datetime

RUN = "final"                    # "dev" para pruebas, "final" para el conjunto definitivo
DEV_LIMIT = 5                    # en "dev", cuántas filas procesar; None para todas


# Fin del periodo: medianoche del 30 de septiembre en Londres (BST), en UTC.
WINDOW_END = datetime.fromisoformat("2026-09-30T23:00:00+00:00")
