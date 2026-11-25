"""Parámetros de construcción del conjunto de datos y de la evaluación."""
from datetime import datetime

RUN = "final"                    # "dev" para pruebas, "final" para el conjunto definitivo
RUN_LME = "final_lme"
DEV_LIMIT = 5                    # en "dev", cuántas filas procesar; None para todas

# Comprobador de evidencias
CHECKER_MODEL = "gpt-oss:20b"
CHECKER_TEMPERATURE = 0.0
CHECKER_NUM_CTX = 16384
CHECKER_THINK = "low"            # gpt-oss: "low", "medium" o "high"

READER_MODEL = "gemma4:12b"
READER_TEMPERATURE = 0.0
# READER_NUM_CTX = 8192
READER_NUM_CTX = 16384
READER_THINK = False           # gemma4: "low", "medium" o "high"; gpt-oss: "low", "medium" o "high"
MEMORY_LIMIT = 6000

# Recuperación con embeddings
EMBED_MODEL = "nomic-embed-text"
EMBED_NUM_CTX = 2048               # contexto máximo del modelo en Ollama
# Cuántos párrafos se agrupan en un fragmento. Un párrafo más largo va solo en su fragmento, entero
CHUNK_CHARS = 1500                 # tamaño objetivo de un fragmento, unos 300-400 tokens
EMBED_NUM_GPU = 0                  # nomic en CPU en todas las condiciones
# A partir de qué tamaño se corta un párrafo
MAX_PARAGRAPH = 4000

# Fin del periodo: medianoche del 30 de septiembre en Londres (BST), en UTC.
WINDOW_END = datetime.fromisoformat("2026-09-30T23:00:00+00:00")
