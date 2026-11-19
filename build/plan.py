"""
python -m build.plan
"""

import json
import random
from datetime import date, timedelta

from paths import PLAN_DIR, REGISTRY_DIR
from settings import RUN, WINDOW_END

SEED = 0
LAST_DAY = WINDOW_END.date()   # última fecha posible de una pregunta

rng = random.Random(SEED)


def visible_from(holder: dict) -> date:
    """Primer día en que una pregunta ya ve a este titular."""
    # aquí se usa known_from, que es el available_at de la evidencia que lo prueba
    # y se le suma un día.
    return date.fromisoformat(holder["known_from"][:10]) + timedelta(days=1)


def random_day(first: date, last: date) -> date:
    """Un día al azar entre first y last, ambos incluidos."""
    return first + timedelta(days=rng.randint(0, (last - first).days))


def names_of(holders: list[dict]) -> list[str]:
    """Nombres y variantes de varios titulares, en una sola lista."""
    names = []
    for holder in holders:
        names.append(holder["name"])
        names.extend(holder["variants"])
    return names


def pick_change(holders: list[dict]) -> tuple[int, dict, dict]:
    """Un cambio al azar: la posición del nuevo titular, el anterior y el nuevo."""
    k = rng.randint(1, len(holders) - 1)
    # Se devuelve el índice y el titular anterior junto al actual,
    # para poder hacer preguntas sobre el cambio
    return k, holders[k - 1], holders[k]


def day_in_office(holder: dict) -> date:
    """Un día al azar en que el corpus muestra a este titular en el cargo.

    Va del día en que es visible al día anterior a su last_seen. Si solo tiene
    un día de publicaciones, es el día siguiente a ese día.
    """
    first = visible_from(holder)
    last = max(first, date.fromisoformat(holder["last_seen"]) - timedelta(days=1))
    return random_day(first, last)


def plan_fact(fact: dict) -> list[dict]:
    """Las 6 especificaciones de un cargo."""
    holders = fact["holders"]
    common = {"fact_id": fact["fact_id"], "role": fact["role"], "role_name": fact["role_name"]}
    questions = []

    # Estado actual: el mismo cambio, preguntado después y antes.
    k, old, new = pick_change(holders)
    # copia de common
    pair = dict(common)
    pair["holders"] = [old["name"], new["name"]]

    questions.append({
        **pair, "question_type": "current_state", "form": "after_change",
        "question_date": day_in_office(new).isoformat(),
        "answer": new["name"], "answer_variants": new["variants"],
        "previous_values": names_of(holders[:k]),
        "evidence": [new["evidence"]],
    })
    questions.append({
        **pair, "question_type": "current_state", "form": "before_change",
        "question_date": day_in_office(old).isoformat(),
        "answer": old["name"], "answer_variants": old["variants"],
        "previous_values": names_of(holders[:k - 1]),
        "evidence": [old["evidence"]],
    })

    # Novedad: si ya se ha publicado que el nuevo titular ocupa el cargo.
    k, old, new = pick_change(holders)
    pair = dict(common)
    pair["holders"] = [old["name"], new["name"]]

    questions.append({
        **pair, "question_type": "novelty", "form": "reported_yes",
        "question_date": random_day(visible_from(new), LAST_DAY).isoformat(),
        "subject": new["name"], "answer": "yes", "answer_variants": [],
        "previous_values": [], "evidence": [new["evidence"]],
    })
    questions.append({
        **pair, "question_type": "novelty", "form": "reported_no",
        "question_date": day_in_office(old).isoformat(),
        "subject": new["name"], "answer": "no", "answer_variants": [],
        "previous_values": [], "evidence": [old["evidence"]],

    })

    # Cronología: quién estaba antes del nuevo, y quién estaba en una fecha pasada.
    k, old, new = pick_change(holders)
    pair = dict(common)
    pair["holders"] = [old["name"], new["name"]]
    
    questions.append({
        **pair, "question_type": "chronology", "form": "predecessor",
        "question_date": random_day(visible_from(new), LAST_DAY).isoformat(),
        "subject": new["name"], "answer": old["name"], "answer_variants": old["variants"],
        "previous_values": names_of(holders[:k - 1]),
        "evidence": [old["evidence"], new["evidence"]],
    })
    questions.append({
        **pair, "question_type": "chronology", "form": "holder_on_date",
        "question_date": random_day(visible_from(new), LAST_DAY).isoformat(),
        "asked_date": day_in_office(old).isoformat(),
        "answer": old["name"], "answer_variants": old["variants"],
        "previous_values": names_of(holders[:k - 1]),
        "evidence": [old["evidence"]],
    })
    return questions


def main():
    registry = json.loads((REGISTRY_DIR / RUN / "registry.json").read_text(encoding="utf-8"))

    plan = []
    for fact in registry:
        plan.extend(plan_fact(fact))
    plan = [{"question_id": f"{RUN}-{i:03d}", **q} for i, q in enumerate(plan, 1)]

    out_dir = PLAN_DIR / RUN
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "plan.json").open("w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    print(f"{len(registry)} cargos, {len(plan)} preguntas. Escrito {out_dir / 'plan.json'}")


if __name__ == "__main__":
    main()
