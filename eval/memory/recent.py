"""Historial reciente, la estrategia de referencia.

Guarda las publicaciones en el orden en que llegan y, al leer, entrega las más
recientes que caben en el límite, ordenadas de la más antigua a la más nueva.
No mira la pregunta ni llama a ningún modelo, así que escribir y leer no
cuestan llamadas.
"""
from eval.memory.memory import Memory, new_cost


def approx_tokens(text: str) -> int:
    """Tokens aproximados, a unos 4 caracteres por token en inglés."""
    return len(text) // 4 + 1


def format_item(item: dict) -> str:
    """Una publicación con el formato del oráculo (fecha y título), pero con el texto entero."""
    return f"[{item['available_at'][:10]}] {item['title']}\n{item['text']}"


def fit(candidates, limit: int) -> list[tuple[str, str]]:
    """Toma candidatos (id, texto) en el orden dado mientras quepan en limit tokens.

    Para en el primero que no cabe. Si el primero ya no cabe solo, lo entrega
    recortado, para no dejar al lector sin nada. Devuelve los elegidos en el
    mismo orden en que llegaron.
    """
    chosen = []
    used = 0
    for item_id, text in candidates:
        size = approx_tokens(text)
        if used + size > limit:
            if not chosen:
                # si no hay nada se incluye el item recortado
                chosen.append((item_id, text[:limit * 4]))
            break
        chosen.append((item_id, text))
        used += size
    return chosen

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
