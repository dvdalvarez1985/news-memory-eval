"""Banco de pruebas sobre el subconjunto de LongMemEval.

python -m eval.run_lme recent

A diferencia de eval.run, cada pregunta tiene su propio historial. Para cada
pregunta se crea una memoria nueva, se le escribe su historial día a día
(incluido el día de la pregunta, porque el benchmark pregunta después de todo el
historial) y después se pregunta.
"""
import json
import sys

from build.lme import to_items
from build.questions import long_date
from eval.memory.oracle import Oracle
from eval.memory.mem0 import Mem0Memory
from eval.memory.mem0_add import Mem0AddMemory
from eval.run import STRATEGIES
from harness.llm import Client
from paths import LME_PATH, PROMPTS_READER_LME_PATH, QUESTIONS_DIR, RESULTS_DIR
from settings import MEMORY_LIMIT, READER_MODEL, READER_NUM_CTX, READER_TEMPERATURE, READER_THINK, RUN_LME


def write_history(memory, items: list[dict]) -> dict:
    """Escribe los items día a día, como en las noticias, y devuelve el coste sumado."""
    total = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency": 0.0}
    day_items = []
    for item in items:
        if day_items and item["available_at"][:10] != day_items[0]["available_at"][:10]:
            cost = memory.write(day_items)
            for key in cost:
                total[key] = total.get(key, 0) + cost[key]
            day_items = []
        day_items.append(item)
    cost = memory.write(day_items)   # el último día, el de la pregunta
    for key in cost:
        total[key] = total.get(key, 0) + cost[key]
    return total # costo total


def main():
    condition = sys.argv[1]
    if condition not in STRATEGIES:
        sys.exit(f"Condición desconocida: {condition}. Usa una de {list(STRATEGIES)}.")

    template = PROMPTS_READER_LME_PATH.read_text(encoding="utf-8")
    with (QUESTIONS_DIR / f"{RUN_LME}.jsonl").open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    instances = {}
    for d in json.loads(LME_PATH.read_text(encoding="utf-8")):
        instances[d["question_id"]] = d

    reader = Client(model=READER_MODEL, window_size=READER_NUM_CTX, temperature=READER_TEMPERATURE, think=READER_THINK)
    reader.chat([{"role": "user", "content": "Reply with OK."}])   # calentamiento

    out_dir = RESULTS_DIR / RUN_LME
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{condition}.jsonl"

    # Reanudar: cada pregunta tiene su propia memoria, así que las ya hechas no
    # influyen en las demás. para empezar de cero hay que borrar el fichero
    done = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["question_id"])

    with out_path.open("a", encoding="utf-8") as out:
        for n, question in enumerate(questions, 1):
            if question["question_id"] in done:
                print("Ya hecho", question["question_id"])
                continue # parchecito para saltarme los ya hechos
            # una memoria nueva por pregunta. el oráculo lee las evidencias de f"{RUN_LME}.jsonl" por eso hay que pasarle el nombre
            if condition == Oracle.name:
                memory = Oracle(RUN_LME)
            elif condition in (Mem0Memory.name, Mem0AddMemory.name):
                memory = STRATEGIES[condition](extract_prompt="mem0_extract_lme.txt")
            else:
                memory = STRATEGIES[condition]()
            # es importante llevar al mismo formato para reutilizar todo lo que se pueda
            write_cost = write_history(memory, to_items(instances[question["question_id"]]))
            response = memory.read(question["question"], question["question_id"], MEMORY_LIMIT)
            lme_date = instances[question["question_id"]]["question_date"]   # '2023/03/21 (Tue) 21:43'
            # el día de la semana sale del dato original, porque question_date solo guarda la fecha
            # # y hay preguntas como "last Friday"
            prompt = template.format(date=long_date(question["question_date"]) + " " + lme_date[11:16], context=response["context"], question=question["question"])
            reader_response = reader.chat([{"role": "user", "content": prompt}])
            row = {
                "question_id": question["question_id"],
                "condition": condition,
                "model": READER_MODEL,
                "question_type": question["question_type"],
                "question": question["question"],
                "answer": question["answer"],
                "llm_response": reader_response["content"],
                "write_cost": write_cost,
                "memory_cost": response["cost"],
                "item_ids": response["item_ids"],
                "prompt_tokens": reader_response["prompt_tokens"],
                "completion_tokens": reader_response["completion_tokens"],
                "latency": round(reader_response["latency"], 3),
                "truncated": reader_response["truncated"],
                "prompt": prompt,
            }
            # memoria que ha visto la pregunta (solo texto, sin vectores), como las fotos de las noticias
            if condition in (Mem0Memory.name, Mem0AddMemory.name):
                snapshots_dir = out_dir / f"{condition}_snapshots"
                snapshots_dir.mkdir(exist_ok=True)
                records = [record for record, vector in memory.get_state()]
                with (snapshots_dir / f"{question['question_id']}.json").open("w", encoding="utf-8") as f:
                    json.dump(records, f, ensure_ascii=False)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{n}/{len(questions)} {question['question_id']} respuesta_llm: {reader_response['content']!r} respuesta: {question['answer']!r}")

    print(f"Escrito {out_path}")


if __name__ == "__main__":
    main()