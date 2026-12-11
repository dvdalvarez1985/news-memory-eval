"""Tokens y caracteres que recibe el lector en cada condición.

python -m eval.tokens
"""
import csv
import json
import statistics

from paths import RESULTS_DIR
from settings import RUN, RUN_LME

LOADS = {
    RUN: ["recent", "rag", "mem0", "mem0_add", "oracle", "no_memory"],
    RUN_LME: ["recent", "rag", "mem0", "mem0_add", "oracle", "no_memory"],
    f"{RUN}_end": ["rag", "mem0", "mem0_equal", "no_memory"],
}


def read_rows(run: str, condition: str) -> dict:
    """question_id -> fila, o {} si la condición no tiene resultados."""
    path = RESULTS_DIR / run / f"{condition}.jsonl"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {row["question_id"]: row for row in map(json.loads, f)}


def context_of(prompt: str) -> str:
    """El texto entre la cabecera ("News:" o "Chat history:") y la pregunta."""
    for header in ("News:\n", "Chat history:\n"):
        if header in prompt:
            start = prompt.index(header) + len(header)
            end = prompt.rindex("\n\nQuestion:")
            return prompt[start:end]
    raise ValueError("prompt sin cabecera de contexto")


def summary(values: list[float]) -> dict:
    q1, median, q3 = statistics.quantiles(values, n=4)
    return {
        "n": len(values),
        "mean": round(statistics.mean(values), 2),
        "std": round(statistics.stdev(values), 2),
        "min": round(min(values), 2),
        "q1": round(q1, 2),
        "median": round(median, 2),
        "q3": round(q3, 2),
        "max": round(max(values), 2),
    }


def main():
    for run, conditions in LOADS.items():
        empty = read_rows(run, "no_memory")   # mismo prompt sin contexto
        rows_out = []
        for condition in conditions:
            rows = read_rows(run, condition)
            if not rows:
                print(f"{run}: {condition} sin resultados, no se incluye")
                continue
            measures = {"prompt_tokens": [], "contexto_tokens": [], "contexto_car": [],
                        "car_por_token": [], "limite_aprox": []}
            truncated = 0
            for question_id, row in rows.items():
                context = context_of(row["prompt"])
                context_tokens = row["prompt_tokens"] - empty[question_id]["prompt_tokens"]
                measures["prompt_tokens"].append(row["prompt_tokens"])
                measures["contexto_tokens"].append(context_tokens)
                measures["contexto_car"].append(len(context))
                if context_tokens > 0:
                    measures["car_por_token"].append(len(context) / context_tokens)
                measures["limite_aprox"].append(len(context) / 4)
                truncated += bool(row.get("truncated"))
            for name, values in measures.items():
                # no_memory no tiene car_por_token así que se salta
                if len(values) > 1:
                    rows_out.append({"condition": condition, "measure": name, **summary(values),
                                     "truncated": truncated})
            print(f"{run}: {condition}, mediana de prompt_tokens {statistics.median(measures['prompt_tokens']):.0f}")
            print(f"{run}: {condition}, máximo de prompt_tokens {max(measures['prompt_tokens']):.0f}")

        out_path = RESULTS_DIR / run / "tokens.csv"
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows_out[0].keys())
            writer.writeheader()
            writer.writerows(rows_out)
        print(f"Escrito {out_path}")


if __name__ == "__main__":
    main()