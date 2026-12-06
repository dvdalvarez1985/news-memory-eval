"""Aciertos por condición y tipo, a partir de los ficheros _judge.

python -m eval.score_lme
"""
import json
import csv

from paths import RESULTS_DIR, QUESTIONS_DIR
from settings import RUN_LME

CONDITIONS = ["no_memory", "recent", "rag", "mem0", "mem0_add", "oracle"]

def read_jsonl(path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def main():
    questions = read_jsonl(QUESTIONS_DIR / f"{RUN_LME}.jsonl")
    scores = []

    for condition in CONDITIONS:
        judged = read_jsonl(RESULTS_DIR / RUN_LME / f"{condition}_judge.jsonl")
        if len(judged) != len(questions):
            # si no se han juzgado todas las preguntas, no se incluyen los resultados
            print(f"{condition}: {len(judged)}/{len(questions)} calificaciones, no se incluye")
            continue

        correct = {"knowledge-update": 0, "temporal-reasoning": 0}
        for j in judged:
            if j["label"] == "correct":
                correct[j["question_type"]] += 1
            scores.append({
                "condition": condition,
                "question_id": j["question_id"],
                "question_type": j["question_type"],
                "answer": j["answer"],
                "llm_response": j["llm_response"],
                "label": j["label"],
            })
        print(f"{condition}: {correct}, total {sum(correct.values())}/{len(judged)}")

    out_path = RESULTS_DIR / RUN_LME / "scores.csv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)
    print(f"Escrito {out_path}")


if __name__ == "__main__":
    main()