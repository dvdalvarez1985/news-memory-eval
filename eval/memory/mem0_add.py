"""Variante de mem0 sin la etapa de actualización.

Extrae los hechos igual que Mem0Memory y los añade todos a la memoria, sin
preguntar al modelo si ya estaban, si cambian otro recuerdo o si hay que borrarlo.
Sirve para medir qué aporta la actualización.
"""
from eval.memory.mem0 import Mem0Memory


class Mem0AddMemory(Mem0Memory):
    name = "mem0_add"

    def update(self, fact: str, vector, date: str, item_ids: list[str], cost: dict):
        """Sin llamada al modelo: el hecho se guarda con el vector que ya tiene."""
        cost["ADD"] = cost.get("ADD", 0) + 1
        self.db.add({"text": fact, "date": date, "item_ids": item_ids}, vector)