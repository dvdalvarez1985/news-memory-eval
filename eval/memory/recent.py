"""Historial reciente, la estrategia de referencia.

Guarda las publicaciones en el orden en que llegan y, al leer, entrega las más
recientes que caben en el límite, ordenadas de la más antigua a la más nueva.
No mira la pregunta ni llama a ningún modelo, así que escribir y leer no
cuestan llamadas.
"""
from eval.memory.memory import Memory, new_cost, fit


def format_item(item: dict) -> str:
    """Una publicación con el formato del oráculo (fecha y título), pero con el texto entero."""
    return f"[{item['available_at'][:10]}] {item['title']}\n{item['text']}"


class RecentMemory(Memory):
    name = "recent"

    def __init__(self):
        self.items = []

    def write(self, items: list[dict]) -> dict:
        self.items.extend(items)
        return new_cost()

    def read(self, query: str, question_id: str, limit: int) -> dict:
        # Candidatos de la más reciente a la más antigua. Es un generador, así que
        # solo se formatean las que se llegan a mirar, no las 10 000 del corpus.
        candidates = ((item["id"], format_item(item)) for item in reversed(self.items))
        chosen = fit(candidates, limit)
        chosen.reverse()   # al lector, de la más antigua a la más nueva
        ids = []
        texts = []
        for item_id, text in chosen:
            ids.append(item_id)
            texts.append(text)
        return {"context": "\n\n".join(texts), "item_ids": ids, "cost": new_cost()}
