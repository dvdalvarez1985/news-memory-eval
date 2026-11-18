"""
python -m build.evidence
"""
import json
from datetime import date, datetime

from corpus_reader import load
from build.corpus import normalize
from harness.llm import Client
from paths import EVIDENCE_DIR, PROMPTS_ROLE_HOLDERS_EVIDENCE_PATH, ROLE_HOLDERS_REVIEWED_PATH
from settings import CHECKER_MODEL, CHECKER_TEMPERATURE, CHECKER_NUM_CTX, CHECKER_THINK, DEV_LIMIT, RUN


# este es el formato de respuesta del llm ver Client. si el llm
# no responde con este formato entonces se puede considerar su respuesta como mala
SCHEMA = {
    "type": "object",
    "properties": {
        "holds_role": {"type": "boolean"},
        "passage": {"type": "string"},
    },
    "required": ["holds_role", "passage"],
}


def load_reviewed() -> list[dict]:
    """Lee las filas aceptadas del fichero JSON de revisión manual."""
    data = json.loads( ROLE_HOLDERS_REVIEWED_PATH.read_text(encoding="utf-8") )

    rows = []
    last_to: dict[str, str] = {}

    for value in data:
        row = value.copy()

        # Esto es para que explote aquí si está mal,
        # solo valida el formato.
        date.fromisoformat(row["from"])
        date.fromisoformat(row["to"])

        # Si keep no está presente, se considera descartada
        keep = row.get("keep", False) 

        row["keep"] = keep

        # Si es la primera fila de ese cargo, prev_to = from y la ventana
        # previa de runs_items queda vacía.
        row["prev_to"] = last_to.get( row["role"], row["from"])

        # se calcula incluso con las descartadas
        # el titular descartado ocupó el cargo de verdad
        # y su salida marca el inicio de la ventana previa
        last_to[row["role"]] = row["to"]

        if row["keep"]:
            rows.append(row)

    return rows


def check(client: Client, template: str, row: dict, item: dict) -> tuple[str, str, dict]:
    """
    Devuelve (status, passage, result).
    status es ok, truncated, invalid_json, not_holding o not_literal.
    """
    """ Prompt
    You will read a UK government news article.
    
    Question: does the article state that {person} holds the position "{role}" at the time of the article?
    
    Rules:
    - Answer only from the article, not from what you know.
    - The article may use a shorter or informal name for the position (for example "Foreign Secretary" or "Home Secretary").
    - If yes, copy one sentence from the article or title that states it. Copy it exactly as written, without changing or shortening it. The sentence must contain the person's name.
    - If the article does not name the person, or names them without saying that they hold that position, answer no and leave the passage empty.
    
    Article published on {published_at}:
    
    {title}
    
    {text}
    """
    prompt = template.format(person=row["person"], role=row["role"],
                             published_at=item["published_at"][:10],
                             title=item["title"], text=item["text"])
    r = client.chat([{"role": "user", "content": prompt}], schema=SCHEMA)
    if r["truncated"]:
        return "truncated", "", r
    try:
        # Aquí intento parsear la respuesta del modelo como JSON y extraer los campos holds_role y passage.
        answer = json.loads(r["content"])
        holds = answer["holds_role"] is True
        passage = normalize(str(answer["passage"]))
    except (json.JSONDecodeError, KeyError, TypeError):
        return "invalid_json", "", r
    if not holds:
        return "not_holding", passage, r
    if not passage or passage not in item["title"] + "\n" + item["text"]:
        return "not_literal", passage, r
    return "ok", passage, r


def runs_items(row: dict, corpus: list[dict]) -> list[dict]:
    """Publicaciones candidatas a evidencia, en orden de publicación.

    En el intervalo entre el titular anterior y el tramo, cualquier publicación
    que mencione a la persona y el cargo, aunque tenga más personas (un
    nombramiento puede anunciarse antes en una nota con varios cargos).
    En el tramo, la misma regla que role_holders.py: solo esa persona y solo
    ese cargo.
    """
    items = []
    for item in corpus:
        day = item["published_at"][:10]
        # row es el holder revisado, item es la publicación candidata
        if row["prev_to"] <= day < row["from"]:
            # Basta con que aparezcan la persona y el cargo, aunque haya más
            if row["person"] in item["people"] and row["role"] in item["roles"]:
                items.append(item)
        elif row["from"] <= day <= row["to"]:
            # Tramo [from, to]. Solo esa persona y solo ese cargo
            if item["people"] == [row["person"]] and item["roles"] == [row["role"]]:
                items.append(item)

    items.sort(key=lambda item: datetime.fromisoformat(item["published_at"]))
    return items


def write_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    template = PROMPTS_ROLE_HOLDERS_EVIDENCE_PATH.read_text(encoding="utf-8")

    # Esta es la clase que se comunica con el modelo LLM usando la API de Ollama. Fijo la ventana de contexto
    # y la temperatura para que sea determinista. THINK es un parámetro que hace que el modelo piense más antes de responder, pero tarda más.
    client = Client(model=CHECKER_MODEL, window_size=CHECKER_NUM_CTX, temperature=CHECKER_TEMPERATURE, think=CHECKER_THINK)
    # Esta es una llamada al modelo para que cargue el modelo. He comprobado que si no lo hago el modelo no responde bien.
    client.chat([{"role": "user", "content": "ok"}])

    rows = load_reviewed()
    if RUN == "dev" and DEV_LIMIT:
        rows = rows[:DEV_LIMIT]
    corpus = load()

    evidence, tries = [], []
    for i, row in enumerate(rows, 1):
        items = runs_items(row, corpus)
        found, tried = None, 0
        for item in items:
            status, passage, r = check(client, template, row, item)
            print(f"{passage} - {status} - {item['url']}")
            tried += 1
            tries.append({
                "role": row["role"], "person": row["person"], "from": row["from"],
                "attempt": tried, "item_id": item["id"], "url": item["url"],
                "published_at": item["published_at"], "status": status, "passage": passage,
                "raw_content": r["content"], "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"], "latency": round(r["latency"], 2),
            })
            if status == "ok":
                found = {"item_id": item["id"], "url": item["url"],
                         "published_at": item["published_at"], "available_at": item["available_at"],
                         "passage": passage}
                break   # Lo que se necesita es la evidencia de cambio con el primero ya es suficiente, no hace falta seguir buscando.
        evidence.append({
            "role": row["role"], "person": row["person"],
            "from": row["from"], "to": row["to"], "prev_to": row["prev_to"],
            "status": "ok" if found else "no_evidence",
            "candidates": len(items), "items_tried": tried,
            "evidence": found,   # None si ninguna publicación pasó la comprobación
        })
        print(f"{i}/{len(rows)} {evidence[-1]['status']:11} {row['person']} | {row['role']}")

    out_dir = EVIDENCE_DIR / RUN
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "evidence.json", evidence)
    write_json(out_dir / "tries.json", tries)

if __name__ == "__main__":
    main()