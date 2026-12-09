"""Preguntas vigentes al final del periodo, sobre la memoria final ya construida.

python -m eval.run_end rag
python -m eval.run_end mem0
python -m eval.run_end mem0_equal

No vuelve a escribir la memoria: carga el estado que guardó eval.run al acabar el
último día. Las preguntas salen de build.end_questions.
"""
import json
import pickle
import sys

from build.questions import long_date
from eval.memory.mem0 import Mem0Memory
from eval.memory.rag import RagMemory
from eval.run import ANSWER_FORMAT
from harness.llm import Client
from paths import PROMPTS_READER_PATH, QUESTIONS_DIR, RESULTS_DIR
from settings import MEMORY_LIMIT, READER_MODEL, READER_NUM_CTX, READER_TEMPERATURE, READER_THINK, RUN

# El límite se cuenta como caracteres / 4. Los recuerdos de mem0 ocupan más tokens
# reales por carácter que los fragmentos de rag. Con 4320, en las 68 preguntas de
# cronología mem0 entrega al lector una mediana de 4.961 tokens, frente a 4.942 de rag.
CONDITIONS = {
    "rag": (RagMemory, MEMORY_LIMIT),
    "mem0": (Mem0Memory, MEMORY_LIMIT),
    "mem0_equal": (Mem0Memory, 4320),
    "no_memory": (Mem0Memory, 0),
}


def main():
    condition = sys.argv[1]
    strategy, limit = CONDITIONS[condition]

    memory = strategy()
    with (RESULTS_DIR / RUN / f"{strategy.name}_state.pkl").open("rb") as f:
        last_day, state, write_costs = pickle.load(f)
    memory.set_state(state)
    print(f"Memoria de {strategy.name} hasta el {last_day}, límite {limit}")

    template = PROMPTS_READER_PATH.read_text(encoding="utf-8")
    with (QUESTIONS_DIR / f"{RUN}_end.jsonl").open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    reader = Client(model=READER_MODEL, window_size=READER_NUM_CTX, temperature=READER_TEMPERATURE, think=READER_THINK)
    reader.chat([{"role": "user", "content": "Reply with OK."}])   # calentamiento

    out_dir = RESULTS_DIR / f"{RUN}_end"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{condition}.jsonl"
    # Sin reanudar: si se corta, se vuelve a lanzar entero (son pocas preguntas)
    with out_path.open("w", encoding="utf-8") as out:
        for n, question in enumerate(questions, 1):
            response = memory.read(question["question"], question["question_id"], limit)
            prompt = template.format(
                date=long_date(question["question_date"]),
                context=response["context"],
                question=question["question"],
                answer_format=ANSWER_FORMAT[question["question_type"]],
            )
            reader_response = reader.chat([{"role": "user", "content": prompt}])
            row = {
                "question_id": question["question_id"],
                "condition": condition,
                "limit": limit,
                "model": READER_MODEL,
                "question_type": question["question_type"],
                "answer": question["answer"],
                "answer_variants": question["answer_variants"],
                "previous_values": question["previous_values"],
                "llm_response": reader_response["content"],
                "memory_cost": response["cost"],
                "item_ids": response["item_ids"],
                "prompt_tokens": reader_response["prompt_tokens"],
                "completion_tokens": reader_response["completion_tokens"],
                "latency": round(reader_response["latency"], 3),
                "truncated": reader_response["truncated"],
                "prompt": prompt,
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{n}/{len(questions)} {question['question_id']} respuesta_llm: {reader_response['content']!r} respuesta: {question['answer']!r}")

    print(f"Escrito {out_path}")


if __name__ == "__main__":
    main()