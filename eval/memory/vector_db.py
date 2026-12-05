"""Base de datos vectorial en memoria, con la estructura de VECTOR_DB del tutorial
https://huggingface.co/blog/ngxson/make-your-own-rag

Cada elemento es una tupla (registro, vector). Los registros solo se añaden al
final, así que la posición de cada uno respeta el orden de llegada (por fecha).
"""
import numpy as np

def cosine_similarity(a, b) -> float:
    """
    La del tutorial, con numpy. Embedder ya normaliza, así que el denominador vale 1.
    El coseno se calcula con numpy porque el original es muy lento
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class VectorDB:
    def __init__(self):
        self.entries = []   # (registro, vector)

    def add(self, record: dict, vector):
        """Añade un registro al final."""
        self.entries.append((record, vector))

    def remove(self, positions: list[int]):
        """Quita los registros de esas posiciones. Los demás conservan su orden."""
        kept = []
        for position, entry in enumerate(self.entries):
            if position not in positions:
                kept.append(entry)
        self.entries = kept

    def get(self, position: int) -> dict:
        """El registro de una posición."""
        record, vector = self.entries[position]
        return record

    def search(self, query_vector) -> list[tuple]:
        """Todos los registros, del más parecido a query_vector al menos, como retrieve de rag.

        Devuelve tuplas (posición, registro, similitud).
        """
        similarities = []
        for position, (record, vector) in enumerate(self.entries):
            similarities.append((position, record, cosine_similarity(query_vector, vector)))
        similarities.sort(key=lambda x: x[2], reverse=True)
        return similarities