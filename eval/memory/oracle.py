import json
from eval.memory.memory import Memory, new_cost

from paths import QUESTIONS_DIR
from settings import RUN


class Oracle(Memory):
    name = "oracle"

    def __init__(self, run: str):
        self.items = {}
        self.questions_data = {}
        _run = run if run else RUN
        with (QUESTIONS_DIR / f"{_run}.jsonl").open(encoding="utf-8") as f:
            questions = [json.loads(line) for line in f]# en orden de llegada
            for q in questions:
                self.questions_data[q["question_id"]] = {
                    "evidence": q["evidence"],
                    "question_date": q["question_date"]
                }


    def write(self, items: list[dict]) -> dict:
        for item in items:
            self.items[item["id"]] = item
        return new_cost()


    def read(self, query: str, question_id: str, limit: int) -> dict:
        """Los pasajes de evidencia disponibles antes de la fecha de la pregunta, con su fecha y título."""
        blocks = []
        ids = []
        q = self.questions_data[question_id]
        for evidence_item in q["evidence"]:
            item_id = evidence_item["item_id"]
            if item_id in self.items:   # solo lo publicado antes del día de la pregunta
                item = self.items[item_id]
                blocks.append(f"[{item['available_at'][:10]}] {item['title']}\n{evidence_item['passage']}")
                ids.append(item_id)
        return {"context": "\n\n".join(blocks), "item_ids": ids, "cost": new_cost()}