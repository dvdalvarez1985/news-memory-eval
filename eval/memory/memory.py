"""Interfaz común de las estrategias de memoria y piezas que comparten.

Todas las estrategias se usan igual desde eval.run. Cada día, la memoria
recibe con write las noticias publicadas ese día, y antes de eso responde con
read a las preguntas del día. Lo que una estrategia entrega con read solo puede
salir de lo que recibió con write, así que una pregunta nunca ve noticias
posteriores a su fecha.

Cada estrategia hereda de Memory e implementa write y read. Las dos devuelven
el coste (llamadas a modelos, tokens y segundos), aunque sea cero, para que
todas se midan igual.
"""


def new_cost() -> dict:
    """Un coste a cero. Las estrategias que llaman a un modelo lo van sumando."""
    cost = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0}
    return cost


def approx_tokens(text: str) -> int:
    """Tokens aproximados, a unos 4 caracteres por token en inglés."""
    return len(text) // 4 + 1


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


class Memory:
    """Contrato de una estrategia de memoria."""

    name = "memory"   # nombre de la condición en eval.run y en los resultados

    def write(self, items: list[dict]) -> dict:
        """Recibe las noticias de un día, en orden de publicación.

        Devuelve el coste de procesarlas (ver new_cost).
        """
        raise NotImplementedError
    
    def read(self, query: str, question_id: str, limit: int) -> dict:
        """Lo que la memoria entrega al lector para una consulta, como mucho limit tokens.

        query es solo el texto de la pregunta, sin respuesta ni evidencias, para
        que ninguna estrategia pueda ver datos de la anotación.

        question_id sólo lo usa el oráculo para encontrar los pasajes exactos que devuelve esta estrategia
        """
        raise NotImplementedError

    def get_state(self):
        """Se devuelve el estado para reanudar una ejecución cortada."""
        return vars(self)

    def set_state(self, state) -> None:
        """Se guarda el estado para reanudar una ejecución cortada."""
        vars(self).update(state)