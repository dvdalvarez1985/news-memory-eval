import json
from eval.memory.memory import Memory, new_cost

from paths import QUESTIONS_DIR
from settings import RUN


class Oracle(Memory):
    name = "oracle"

    def __init__(self):
        self.items = {}
        self.questions_data = {}
        with (QUESTIONS_DIR / f"{RUN}.jsonl").open(encoding="utf-8") as f:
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
        q = self.questions_data[question_id]
        for evidence_item in q["evidence"]:
            item = self.items[evidence_item["item_id"]]
            if item["available_at"] < q["question_date"]:   # antes de las 00:00 UTC de ese día
                blocks.append(f"[{item['available_at'][:10]}] {item['title']}\n{evidence_item['passage']}")
        return {"context": "\n\n".join(blocks), "cost": new_cost()}