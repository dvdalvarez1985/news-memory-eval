"""
python -m eval.run oracle
python -m eval.run no_memory
"""
import json
import sys
import time
import pickle
from datetime import date, timedelta

from build.questions import long_date
from corpus_reader import load
from harness.llm import Client
from paths import PROMPTS_READER_PATH, QUESTIONS_DIR, RESULTS_DIR
from settings import READER_MODEL, READER_NUM_CTX, READER_TEMPERATURE, RUN, READER_THINK, MEMORY_LIMIT
from build.plan import LAST_DAY

from eval.memory.no_memory import NoMemory
from eval.memory.oracle import Oracle
from eval.memory.recent import RecentMemory
from eval.memory.rag import RagMemory
from eval.memory.mem0 import Mem0Memory
from eval.memory.mem0_add import Mem0AddMemory

STRATEGIES = {NoMemory.name: NoMemory, Oracle.name: Oracle,
              RecentMemory.name: RecentMemory, RagMemory.name: RagMemory,
              Mem0Memory.name: Mem0Memory, Mem0AddMemory.name: Mem0AddMemory}

VARIANTS = {
    Mem0Memory.name: 4320,
    Mem0AddMemory.name: 4320,
}

# El límite se cuenta como caracteres / 4. Los recuerdos de mem0 ocupan más tokens
# reales por carácter que los fragmentos de rag, y con 6000 entregaban al lector
# alrededor de un 35 % más de tokens.
ANSWER_FORMAT = {
    "novelty": 'Reply with only "yes" or "no".',
    "current_state": "Reply with only the person's full name.",
    "chronology": "Reply with only the person's full name.",
}

def by_day(rows: list[dict], key: str) -> dict:
    """
    Agrupa las filas por los diez primeros caracteres de key (la fecha).
    Ejemplo: "available_at": "2025-02-04T00:00:00+00:00"
    
    Recordar que available_at se agrega al corpus en corpus.py
    p["available_at"] = to_utc(updated if updated != published else published)
    """
    groups = {}
    for row in rows:
        day = row[key][:10]
        if day not in groups:
            groups[day] = []
        groups[day].append(row)
    return groups


def days(corpus: list[dict], questions: list[dict]) -> list[tuple]:
    """(día, noticias del día, preguntas del día) para cada día del periodo, incluso los vacíos.

    Los días son de calendario UTC. corpus va ordenado por available_at, que es
    como lo devuelve load(), así que las noticias de cada día también.
    """
    news_by_day = by_day(corpus, "available_at")
    questions_by_day = by_day(questions, "question_date")
    result = []
    day = date.fromisoformat(corpus[0]["available_at"][:10])
    while day <= LAST_DAY:
        key = day.isoformat()
        result.append((key, news_by_day.get(key, []), questions_by_day.get(key, [])))
        day += timedelta(days=1)
    return result


def main():
    condition = sys.argv[1]
    if condition not in list(STRATEGIES):
        sys.exit(f"Condición desconocida: {condition}. Usa una de {list(STRATEGIES)}.")

    # se instancia la clase de la estrategia
    memory = Oracle(RUN) if condition == Oracle.name else STRATEGIES[condition]()

    template = PROMPTS_READER_PATH.read_text(encoding="utf-8")
    with (QUESTIONS_DIR / f"{RUN}.jsonl").open(encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    # conjuto de datos completo
    corpus = load()

    reader = Client(model=READER_MODEL, window_size=READER_NUM_CTX, temperature=READER_TEMPERATURE, think=READER_THINK)
    # Llamada de calentamiento: carga el modelo antes de medir la primera pregunta.
    reader.chat([{"role": "user", "content": "Reply with OK."}])

    out_dir = RESULTS_DIR / RUN
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{condition}.jsonl"
    # coste de write, una línea por día
    writes_path = out_dir / f"{condition}_writes.jsonl"
    state_path = out_dir / f"{condition}_state.pkl"

    # Reanudo el estado de la memoria al final del último día terminado
    last_day = ""
    write_costs = []
    if state_path.exists():
        with state_path.open("rb") as f:
            last_day, state, write_costs = pickle.load(f)
        memory.set_state(state)
    done = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["question_id"])
    answered = len(done)

    with out_path.open("a", encoding="utf-8") as out:
        for day, day_news, day_questions in days(corpus, questions):
            print("Current day: " + str(day))
            if day <= last_day:
                print("Day already procesed")
                continue   # ya está en la memoria porque el estado cargado ya la incluye
            # 1. Se hacen las preguntas del día
            for question in day_questions:
                if question["question_id"] in done:
                    continue   # respondida antes del corte, con la misma memoria
                response = memory.read(question["question"], question["question_id"], VARIANTS.get(condition, MEMORY_LIMIT))
                # creo el prompt con la fecha, el contexto y la pregunta
                prompt = template.format(
                    date=long_date(question["question_date"]),
                    context=response["context"],
                    question=question["question"],
                    answer_format=ANSWER_FORMAT[question["question_type"]]
                )
                reader_response = reader.chat([{"role": "user", "content": prompt}])
                row = {
                    "question_id": question["question_id"],
                    "condition": condition,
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
                out.flush()   # si se interrumpe, lo ya respondido queda escrito
                answered += 1
                print(f"{answered}/{len(questions)} {day} {question['question_id']} respuesta_llm: {reader_response['content']!r} respuesta: {question["answer"]!r}")

            # Foto de la memoria que han visto las preguntas del día (solo texto, sin vectores),
            # para separar en los fallos "no se guardó" de "no se recuperó"
            if day_questions and condition in (Mem0Memory.name, Mem0AddMemory.name):
                snapshots_dir = out_dir / f"{condition}_snapshots"
                snapshots_dir.mkdir(exist_ok=True)
                records = [record for record, vector in memory.get_state()]
                with (snapshots_dir / f"{day}.json").open("w", encoding="utf-8") as f:
                    json.dump(records, f, ensure_ascii=False)

            # 2. Al finalizar el día se tienen todas las noticias y se deben pasar a la memoria
            cost = memory.write(day_news)
            write_costs.append({"day": day, "items": len(day_news), "cost": cost})

            # 3. Se guarda el estado.
            print("Saving sate")
            # Primero se guarda en .tmp, para que un corte no deje el fichero a medias
            tmp = state_path.with_suffix(".tmp")
            with tmp.open("wb") as f:
                pickle.dump((day, memory.get_state(), write_costs), f)
            # Parece que el antivirus u otro proceso lo puede abrir y me puede dar error.
            for attempt in range(10):
                try:
                    tmp.replace(state_path)
                    break
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.5)

    # Al final es que se guardan todos los costes de escritura en la memoria
    with writes_path.open("w", encoding="utf-8") as writes:
        for line in write_costs:
            writes.write(json.dumps(line) + "\n")
    
    print(f"Escrito {out_path} y {writes_path}")


if __name__ == "__main__":
    main()