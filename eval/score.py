"""
python -m eval.score            # results/final, preguntas de questions/final.jsonl
python -m eval.score final_end  # results/final_end, preguntas de questions/final_end.jsonl
"""
import csv
import json
import sys

from eval.classify import classify, mentions
from paths import RESULTS_DIR, QUESTIONS_DIR
from settings import RUN

CONDITIONS = ["no_memory", "recent", "rag", "mem0", "mem0_add", "oracle", "mem0_equal"]

def read_jsonl(path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def name_in_context(question: dict, prompt: str) -> int:
    """1 si el nombre necesario está en el contexto y 0 si no. Vacío en reported_no."""
    if question["form"] == "reported_no":
        # lo correcto es que la noticia aún no exista
        return -1
    if question["form"] == "reported_yes":
        # la respuesta es "yes", así que se busca a la persona
        names = [question["subject"]]
    else:
        names = [question["answer"]] + question["answer_variants"]
    # sin la pregunta
    context = prompt[:prompt.rindex("Question:")]
    return int(mentions(context, names))


def known_without_memory(run: str, questions: dict) -> set[str]:
    """Preguntas que el lector acierta sin memoria.

    Si la ejecución no tiene no_memory (al final del periodo), se usa la del experimento
    principal: las preguntas son las mismas y se emparejan por question_id.
    """
    path = RESULTS_DIR / run / "no_memory.jsonl"
    if not path.exists():
        # para usar las respuestas originales a todo el conjunto de preguntas
        # los ids son los mismos
        path = RESULTS_DIR / RUN / "no_memory.jsonl"
    known = set()
    for result in read_jsonl(path):
        question = questions.get(result["question_id"])
        if question and classify(question["question_type"], question["answer"], question["answer_variants"],
                                 question["previous_values"], result["llm_response"]) == "correct":
            known.add(question["question_id"])
    return known


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else RUN
    questions = {q["question_id"]: q for q in read_jsonl(QUESTIONS_DIR / f"{run}.jsonl")}
    scores = []
    # preguntas que el lector acierta sin memoria
    known = known_without_memory(run, questions)

    for condition in CONDITIONS:
        path = RESULTS_DIR / run / f"{condition}.jsonl"
        if not path.exists():
            continue
        results = read_jsonl(path)
        if len(results) != len(questions):
            print(f"{condition}: {len(results)}/{len(questions)} respuestas, no se incluye")
            continue

        correct = {"novelty": 0, "current_state": 0, "chronology": 0}
        for result in results:
            question = questions[result["question_id"]]
            label = classify(question["question_type"], question["answer"], question["answer_variants"],
                             question["previous_values"], result["llm_response"])
            if label == "correct":
                correct[question["question_type"]] += 1

            scores.append({
                "condition": condition,
                "question_id": question["question_id"],
                "fact_id": question["fact_id"],
                "question_type": question["question_type"],
                "form": question["form"],
                "question_date": question["question_date"],
                "answer": question["answer"],
                "llm_response": result["llm_response"],
                "label": label,
                "has_previous": int(bool(question["previous_values"])),
                "known_without_memory": int(question["question_id"] in known),
                "name_in_context": name_in_context(question, result["prompt"]),
            })
        print(f"{condition}: {correct}, total {sum(correct.values())}/{len(results)}")

    out_path = RESULTS_DIR / run / "scores.csv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)
    print(f"Escrito {out_path}")


if __name__ == "__main__":
    main()
