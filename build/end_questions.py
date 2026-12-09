"""Preguntas cuya respuesta no caduca, con la fecha cambiada al final del periodo.

python -m build.end_questions

Aquí se guardan las preguntas que no caducan, con la fecha cambiada al final del periodo.

Las preguntas que no caducan son:
predecessor, "Who was the UK {role_name} immediately before {subject}?"
holder_on_date, "Who was the UK {role_name} on {asked_date}?"
reported_yes, Does the news report {subject} as UK {role_name}?"
Las preguntas que caducan son:
after_change, "Who is the current UK {role_name}?", el titular puede haber cambiado
before_change, "Who is the current UK {role_name}?", el titular puede haber cambiado
reported_no, "Does the news report {subject} as UK {role_name}?", porque después del nombramiento la respuesta pasa a ser si
"""

import json
from datetime import timedelta

from build.plan import LAST_DAY
from paths import QUESTIONS_DIR
from settings import RUN

# Esta es la fecha en la que ya están escritas todas las noticias
END_DATE = (LAST_DAY + timedelta(days=1)).isoformat()
# el pasado no cambia
STILL_TRUE = ["predecessor", "holder_on_date", "reported_yes"]


def main():
    selected = []
    with (QUESTIONS_DIR / f"{RUN}.jsonl").open(encoding="utf-8") as f:
        for line in f:
            question = json.loads(line)
            if question["form"] in STILL_TRUE:
                question["question_date"] = END_DATE
                selected.append(question)

    out_path = QUESTIONS_DIR / f"{RUN}_end.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for question in selected:
            f.write(json.dumps(question, ensure_ascii=False) + "\n")
    print(f"{len(selected)} preguntas con fecha {END_DATE}. Escrito {out_path}")


if __name__ == "__main__":
    main()