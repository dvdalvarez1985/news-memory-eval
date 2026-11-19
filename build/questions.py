"""
python -m build.questions
"""
import json
from datetime import date

from paths import PLAN_DIR, QUESTIONS_DIR
from settings import RUN

TEMPLATES = {
    "after_change": "Who is the current UK {role_name}?",
    "before_change": "Who is the current UK {role_name}?",
    "reported_yes": "Does the news report {subject} as UK {role_name}?",
    "reported_no": "Does the news report {subject} as UK {role_name}?",
    "predecessor": "Who was the UK {role_name} immediately before {subject}?",
    "holder_on_date": "Who was the UK {role_name} on {asked_date}?",
}

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def long_date(iso_date: str) -> str:
    """'2026-03-14' -> '14 March 2026'."""
    day = date.fromisoformat(iso_date)
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


def make_question(spec: dict) -> dict:
    """La especificación con el texto de la pregunta añadido."""
    values = {"role_name": spec["role_name"]}
    if "subject" in spec:
        values["subject"] = spec["subject"]
    if "asked_date" in spec:
        values["asked_date"] = long_date(spec["asked_date"])
    question = dict(spec)
    question["question"] = TEMPLATES[spec["form"]].format(**values)
    return question


def main():
    plan = json.loads((PLAN_DIR / RUN / "plan.json").read_text(encoding="utf-8"))

    out_path = QUESTIONS_DIR / f"{RUN}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for spec in plan:
            f.write(json.dumps(make_question(spec), ensure_ascii=False) + "\n")

    print(f"{len(plan)} preguntas. Escrito {out_path}")


if __name__ == "__main__":
    main()