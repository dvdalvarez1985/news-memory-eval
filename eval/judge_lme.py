# https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py

"""Juez de LongMemEval: decide si cada respuesta es correcta.

python -m eval.judge_lme rag

Una respuesta "unknown" se marca como abstained sin llamar al modelo
"""
import json
import sys

from eval.classify import words
from harness.llm import Client
from paths import PROMPTS_DIR, RESULTS_DIR
from settings import CHECKER_MODEL, CHECKER_NUM_CTX, CHECKER_TEMPERATURE, CHECKER_THINK, RUN_LME


def main():
    condition = sys.argv[1]
    templates = {
        # https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py#L29-L34
        "knowledge-update": (PROMPTS_DIR / "judge_lme_ku.txt").read_text(encoding="utf-8"),
        "temporal-reasoning": (PROMPTS_DIR / "judge_lme_tr.txt").read_text(encoding="utf-8")
    }

    with (RESULTS_DIR / RUN_LME / f"{condition}.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    out_path = RESULTS_DIR / RUN_LME / f"{condition}_judge.jsonl"

    # Reanudar: cada pregunta tiene su propia memoria, así que las ya hechas no
    # influyen en las demás. para empezar de cero hay que borrar el fichero
    done = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["question_id"])

    judge = Client(model=CHECKER_MODEL, window_size=CHECKER_NUM_CTX,
                   temperature=CHECKER_TEMPERATURE, think=CHECKER_THINK)

    with out_path.open("a", encoding="utf-8") as out:
        for n, row in enumerate(rows, 1):
            latency = 0.0
            if row["question_id"] in done:
                continue
            if words(row["llm_response"]).strip() == "unknown":
                label = "abstained"
                judge_output = ""
            else:
                prompt = templates[row["question_type"]].format(
                    question=row["question"], answer=row["answer"], response=row["llm_response"])
                reply = judge.chat([{"role": "user", "content": prompt}])
                judge_output = reply["content"]
                latency = reply["latency"]

                # https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py#L113
                label = "correct" if "yes" in judge_output.lower() else "wrong"
            out.write(json.dumps({"question_id": row["question_id"], "condition": condition,
                                  "question_type": row["question_type"], "label": label,
                                  "judge_model": CHECKER_MODEL, "judge_output": judge_output,
                                  "latency": round(latency, 3),"answer": row["answer"],
                                  "llm_response": row["llm_response"]},
                                 ensure_ascii=False) + "\n")
            out.flush()
            print(f"{n}/{len(rows)} {row['question_id']} {label}")


if __name__ == "__main__":
    main()