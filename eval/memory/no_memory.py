from eval.memory.memory import Memory, new_cost

class NoMemory(Memory):
    name = "no_memory"

    def write(self, items: list[dict]) -> dict:
        return new_cost()

    def read(self, query: str, question_id: str, limit: int) -> dict:
        return {"context": "No news available.", "item_ids": [], "cost": new_cost()}