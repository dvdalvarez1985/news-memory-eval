"""
python -m build.role_holders
"""
import json
from datetime import datetime

from corpus_reader import load
from paths import ROLE_HOLDERS_PATH


items_by_role = {}
# El corpus viene ordenado por available_at (cuando la memoria ve cada
# artículo, que es la fecha de la última actualización si la hubo) y aquí
# se reordena por published_at, porque lo que interesa es quién ocupaba el
# cargo en cada fecha. Sin reordenar, un artículo actualizado meses después
# caería en el tramo de otro titular y partiría tramos o crearía cambios
# de titular que no existen.
for item in sorted(load(), key=lambda a: datetime.fromisoformat(a["published_at"])):
    # no se cuantas saldrán de aquí pero para hacerlo fácil por ahora
    # solo me interesan los artículos con una sola persona y un solo cargo
    if len(item["people"]) == 1 and len(item["roles"]) == 1:
        role = item["roles"][0]
        if role not in items_by_role:
            items_by_role[role] = []
        items_by_role[role].append(item)

rows = []
for role, items in items_by_role.items():
    runs = [] # presuntos tramos de titularidad de un cargo
    # Se recorre la lista de artículos y se agrupan en tramos (runs) por persona.
    for item in items:
        person = item["people"][0] # esta persona es la que se supone ocupa el cargo en este artículo
        if runs and runs[-1]["person"] == person: # si el artículo es del mismo titular que el tramo actual
            runs[-1]["last"] = item
            runs[-1]["items"] += 1
        else:
            runs.append({"person": person, "first": item, "last": item, "items": 1})

    # Solo me interesan los cargos con más de un titular. 
    # Si un cargo solo tiene un titular, no hay tramos que mostrar porque queda abierto.
    people = {r["person"] for r in runs}
    if len(people) < 2:
        continue
    for r in runs:
        rows.append({
            "role": role,
            "person": r["person"],
            "from": r["first"]["published_at"][:10],
            "to": r["last"]["published_at"][:10],
            "items": r["items"],
            "first_item": r["first"]["url"],
            "last_item": r["last"]["url"],
        })


ROLE_HOLDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
with ROLE_HOLDERS_PATH.open("w", encoding="utf-8", newline="") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)

print(f"{len({r['role'] for r in rows})} roles with more than one holder, {len(rows)} runs. Written {ROLE_HOLDERS_PATH}")
