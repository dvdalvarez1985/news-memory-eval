"""
python -m eval.score oracle
"""
import json
import sys

from eval.classify import classify
from paths import QUESTIONS_DIR, RESULTS_DIR
from settings import RUN


def read_jsonl(path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    condition = sys.argv[1]
    results = read_jsonl(RESULTS_DIR / RUN / f"{condition}.jsonl")

    wrong = 0

    print("Preguntas incorrectas:")
    for result in results:
        label = classify( result["question_type"], result["answer"], result["answer_variants"], result["previous_values"], result["llm_reply"])
        if label != "correct":
            wrong += 1
            print(f"  esperada: {results['answer']}   respuesta: {result['llm_reply']!r}")

    print("Resultados:")
    print(f"{condition}: {len(results)} respuestas, {wrong} incorrectas, correctas: {len(results) - wrong} \n")


if __name__ == "__main__":
    main()
