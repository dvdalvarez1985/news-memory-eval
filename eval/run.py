"""
python -m eval.run oracle
python -m eval.run no_memory
"""
import json
import sys

from build.questions import long_date
from corpus_reader import load
from eval.oracle import oracle_context
from harness.llm import Client
from paths import PROMPTS_READER_PATH, QUESTIONS_DIR, RESULTS_DIR
from settings import READER_MODEL, READER_NUM_CTX, READER_TEMPERATURE, RUN, READER_THINK

CONDITIONS = ["no_memory", "oracle"]

ANSWER_FORMAT = {
    "novelty": 'Reply with only "yes" or "no".',
    "current_state": "Reply with only the person's full name.",
    "chronology": "Reply with only the person's full name.",
}

def news_for(condition: str, question: dict, items: dict) -> str:
    """El bloque de noticias que recibe el lector en esta condición."""
    if condition == "oracle":
        return oracle_context(question, items)
    return "No news available."


def main():
    condition = sys.argv[1]
    if condition not in CONDITIONS:
        sys.exit(f"Condición desconocida: {condition}. Usa una de {CONDITIONS}.")

    template = PROMPTS_READER_PATH.read_text(encoding="utf-8")
    with (QUESTIONS_DIR / f"{RUN}.jsonl").open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    items = {}
    for item in load():
        items[item["id"]] = item

    reader = Client(model=READER_MODEL, window_size=READER_NUM_CTX, temperature=READER_TEMPERATURE, think=READER_THINK)
    # Llamada de calentamiento: carga el modelo antes de medir la primera pregunta.
    reader.chat([{"role": "user", "content": "Reply with OK."}])

    out_dir = RESULTS_DIR / RUN
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{condition}.jsonl"
    with out_path.open("w", encoding="utf-8") as out:
        for i, question in enumerate(questions, 1):
            # creo el prompt con la fecha, el contexto y la pregunta
            prompt = template.format(
                date=long_date(question["question_date"]),
                context=news_for(condition, question, items),
                question=question["question"],
                answer_format=ANSWER_FORMAT[question["question_type"]]
            )
            reply = reader.chat([{"role": "user", "content": prompt}])
            row = {
                "question_id": question["question_id"],
                "condition": condition,
                "model": READER_MODEL,
                "question_type": question["question_type"],
                "answer": question["answer"],
                "answer_variants": question["answer_variants"],
                "previous_values": question["previous_values"],
                "llm_reply": reply["content"],
                "prompt_tokens": reply["prompt_tokens"],
                "completion_tokens": reply["completion_tokens"],
                "latency": round(reply["latency"], 3),
                "truncated": reply["truncated"],
                "prompt": prompt,
            }

            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()   # si se interrumpe, lo ya respondido queda escrito - después tengo que implementar reanudar si se interrumpe antes de finalizar.
            print(f"{i}/{len(questions)} {question['question_id']} {reply['content']!r}")

    print(f"Escrito {out_path}")


if __name__ == "__main__":
    main()
