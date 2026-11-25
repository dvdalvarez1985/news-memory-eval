"""Aciertos por condición y tipo, a partir de los ficheros _judge.

python -m eval.score_lme recent
"""
import json
import sys

from paths import RESULTS_DIR
from settings import RUN_LME


def main():
    condition = sys.argv[1]
    with (RESULTS_DIR / RUN_LME / f"{condition}_judge.jsonl").open(encoding="utf-8") as f:
        judged = [json.loads(line) for line in f]
    
    wrong = 0
    
    print("Preguntas incorrectas:")
    for j in judged:
        label = j["label"]
        if label != "correct":
            wrong += 1
            print(f"esperada: {j['answer']}   respuesta: {j['llm_response']!r}")
    
    print("Resultados:")
    print(f"{condition}: {len(judged)} respuestas, {wrong} incorrectas, correctas: {len(judged) - wrong} \n")


if __name__ == "__main__":
    main()