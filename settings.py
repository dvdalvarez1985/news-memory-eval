"""Parámetros de construcción del conjunto de datos y de la evaluación."""
from datetime import datetime

RUN = "final"                    # "dev" para pruebas, "final" para el conjunto definitivo
DEV_LIMIT = 5                    # en "dev", cuántas filas procesar; None para todas

# Comprobador de evidencias
CHECKER_MODEL = "gpt-oss:20b"
CHECKER_TEMPERATURE = 0.0
CHECKER_NUM_CTX = 16384
CHECKER_THINK = "low"            # gpt-oss: "low", "medium" o "high"
