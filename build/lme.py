"""Subconjunto de LongMemEval-S: todas las knowledge-update y 60 temporal-reasoning con todas sus sesiones de evidencia anotadas, sin abstención

python -m build.lme
"""
import json
import random

from paths import LME_PATH, QUESTIONS_DIR
from settings import RUN_LME


def fully_annotated(instance: dict) -> bool:
    """True si todas las sesiones de evidencia tienen algún turno marcado con has_answer."""
    for session_id, session in zip(instance["haystack_session_ids"], instance["haystack_sessions"]):
        # es una sesión de evidencia
        if session_id in instance["answer_session_ids"]:
            # ningún turno está marcado
            if not any(turn.get("has_answer") for turn in session):
                # se descarta la pregunta
                return False
    return True


def to_iso(lme_date: str) -> str:
    """'2023/04/23 (Sun) 08:57' -> '2023-04-23T08:57:00+00:00'."""
    return lme_date[:10].replace("/", "-") + "T" + lme_date[-5:] + ":00+00:00"


def to_items(instance: dict) -> list[dict]:
    """Cada sesión como una noticia (id, available_at, title, text), ordenadas por fecha."""
    items = []
    for session_id, session_date, session in zip(instance["haystack_session_ids"], instance["haystack_dates"], instance["haystack_sessions"]):
        text = "\n".join(f"{turn['role']}: {turn['content']}" for turn in session)
        # items.append({"id": session_id, "available_at": to_iso(session_date), "title": "Chat session", "text": text})
        items.append({"id": session_id, "available_at": to_iso(session_date), "title": "Chat session " + session_date[11:16], "text": text})   # '(Sun)'
    items.sort(key=lambda item: item["available_at"])   # se ordena por available_at
    return items


def main():
    data = json.loads(LME_PATH.read_text(encoding="utf-8"))
    # Cada pregunta tiene que cumplir tres condiciones a la vez ser del tipo correcto, que su id no termine en _abs y que fully_annotated sea True
    updates = [d for d in data if d["question_type"] == "knowledge-update" and not d["question_id"].endswith("_abs") and fully_annotated(d)]
    temporal = [d for d in data if d["question_type"] == "temporal-reasoning" and not d["question_id"].endswith("_abs") and fully_annotated(d)]
    # todas las update y 60 temporal-reasoning
    selected = updates + random.Random(0).sample(temporal, 60)

    with (QUESTIONS_DIR / f"{RUN_LME}.jsonl").open("w", encoding="utf-8") as out:
        for d in selected:
            evidence = []   # los turnos marcados con has_answer
            for session_id, session in zip(d["haystack_session_ids"], d["haystack_sessions"]):
                for turn in session:
                    if turn.get("has_answer"):
                        evidence.append({"item_id": session_id, "passage": f"{turn['role']}: {turn['content']}"})
            question = {"question_id": d["question_id"], "question_type": d["question_type"],
                        "question": d["question"], "answer": str(d["answer"]),
                        "answer_variants": [], "previous_values": [],
                        "question_date": to_iso(d["question_date"])[:10], "evidence": evidence}
            out.write(json.dumps(question, ensure_ascii=False) + "\n")
    print(f"{len(selected)} preguntas")


if __name__ == "__main__":
    main()