"""
python -m eval.score
"""
import csv
import json

from eval.classify import classify, mentions
from paths import RESULTS_DIR, QUESTIONS_DIR
from settings import RUN

CONDITIONS = ["no_memory", "recent", "rag", "mem0", "mem0_add", "oracle"]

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


def main():
    questions = {q["question_id"]: q for q in read_jsonl(QUESTIONS_DIR / f"{RUN}.jsonl")}
    scores = []
    # preguntas que el lector acierta sin memoria
    known = set()

    for condition in CONDITIONS:
        results = read_jsonl(RESULTS_DIR / RUN / f"{condition}.jsonl")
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
                if condition == "no_memory":
                    known.add(question["question_id"])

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

    out_path = RESULTS_DIR / RUN / "scores.csv"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=scores[0].keys())
        writer.writeheader()
        writer.writerows(scores)
    print(f"Escrito {out_path}")


if __name__ == "__main__":
    main()
