"""Memoria gestionada al estilo de Mem0.

update_message adapta get_update_memory_messages de mem0
https://github.com/mem0ai/mem0/blob/94c3fe9f238f3dbf29c9ce98643bd71eb13077cd/mem0/configs/prompts.py#L406-L460
mem0 tiene licencia Apache 2.0. Ver LICENSES/mem0-Apache-2.0.txt
Cambios: 
Se quitan las dos instrucciones que solo tienen sentido si la respuesta es
la memoria entera porque en esta versión se piden solo los cambios
(Return only the elements whose event is ADD, UPDATE or DELETE)
El borrado se marca con DELETE. Además, se trata un solo hecho
por mensaje, como en el Algoritmo 1 del artículo
No se escribe la plantilla de respuesta porque el esquema EVENTS
se pasa a ollama (sin old_memory porque el código ya lo conoce)

Los recuerdos se guardan en un VectorDB, cada uno como {"text", "date", "item_ids"}.
"""
import json
import time

from eval.memory.memory import fit, new_cost, Memory
from eval.memory.rag import DOCUMENT, QUERY, split_text
from eval.memory.vector_db import VectorDB
from harness.embed import Embedder
from harness.llm import Client
from paths import PROMPTS_DIR
from settings import EMBED_MODEL, EMBED_NUM_CTX, EMBED_NUM_GPU, MAX_PARAGRAPH, READER_MODEL, READER_NUM_CTX

TOP_S = 10   # recuerdos parecidos por hecho (s = 10 en el artículo)
# Tamaño máximo de un lote: media ventana en tokens aproximados (4 caracteres por token)
# el resto queda para el prompt y la respuesta. Las noticias más largas se
# parten entre párrafos con split_long.
MAX_CHARS = READER_NUM_CTX // 2 * 4

# esquema json para la respuesta de la extracción
FACTS = {
    "type": "object",
    "required": ["facts"],
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "string"
                }
            }
        }
    }
# esquema json para la respuesta de la actualización
EVENTS = {
    "type": "object",
    "required": ["memory"], 
    "properties": {
        "memory": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "text", "event"],
                "properties": {
                    "id": {
                        "type": "string"
                        },
                    "text": {
                        "type": "string"
                        },
                    "event": {
                        "type": "string",
                        "enum": ["ADD", "UPDATE", "DELETE", "NONE"]
                        }
                    }
                }
            }
        }
    }


def format_item(item: dict) -> str:
    return f"[{item['available_at'][:10]}] {item['title']}\n{item['text']}"


def split_long(items: list[dict], size: int = MAX_CHARS) -> list[dict]:
    """Cada noticia en trozos de párrafos seguidos hasta size caracteres (MAX_CHARS si no se
    indica), como en rag, con el mismo id. 
    size es un parche para algo que me pasó cuando una noticia tenía muchos hechos
    y el llm podía devolver un json invalido porque se pasaba de la ventana máxima
    así que ahora se parte en trozos más pequeños
    También me paso cuando el modelo noparaba de hablar y se cortaba la respuesta
    """
    pieces = []
    for item in items:
        for text in split_text(item["text"], size):
            piece = item.copy()    # mismo id, fecha y título que la noticia
            piece["text"] = text   # solo cambia el texto
            pieces.append(piece)
    return pieces


def make_batches(items: list[dict]) -> list[list[dict]]:
    """Noticias seguidas del día hasta MAX_CHARS caracteres."""
    batches, current, size = [], [], 0
    for item in items:
        # Si la noticia no cabe, se cierra el lote. Una noticia sola puede pasar de
        # MAX_CHARS por unos pocos caracteres (fecha y título), porque split_long solo
        # limita el texto. El lote mayor del corpus tiene 32.852 caracteres.
        if current and size + len(format_item(item)) > MAX_CHARS:
            batches.append(current)
            current, size = [], 0
        # agregamos el próximo item
        current.append(item)
        size += len(format_item(item))
    # el último lote, que queda abierto al acabar el bucle
    if current:
        batches.append(current)
    return batches


def update_message(prompt: str, old: list[dict], fact: str) -> str:
    """El mensaje de get_update_memory_messages de Mem0 para un solo hecho.

    Se quita la plantilla de respuesta (la sustituye el esquema EVENTS sin el campo old_memory
    que no hace falta porque ya conozco el old que hay que hacerle update)
    y las dos instrucciones que piden devolver la memoria entera, y se añade que solo se
    devuelvan los cambios.
    
    https://github.com/mem0ai/mem0/blob/94c3fe9f238f3dbf29c9ce98643bd71eb13077cd/mem0/configs/prompts.py#L406-L460
    """
    if old:
        memory = ("Below is the current content of my memory which I have collected till now. "
                  "You have to update it in the following format only:\n\n```\n" + json.dumps(old) + "\n```")
    else:
        memory = "Current memory is empty."
    return (prompt + "\n\n" + memory + "\n\n"
            "The new retrieved facts are mentioned in the triple backticks. You have to analyze the new "
            "retrieved facts and determine whether these facts should be added, updated, or deleted in the memory.\n\n"
            "```\n" + json.dumps([fact]) + "\n```\n\n"
            "Follow the instruction mentioned below:\n"
            "- Do not return anything from the custom few shot prompts provided above.\n"
            "- If the current memory is empty, then you have to add the new retrieved facts to the memory.\n"
            "- If there is an addition, generate a new key and add the new memory corresponding to it.\n"
            "- If there is an update, the ID key should remain the same and only the value needs to be updated.\n"
            "- Return only the elements whose event is ADD, UPDATE or DELETE.\n\n"
            "Do not return anything except the JSON format.")


def add_cost(cost: dict, reply: dict):
    # voy sumando todos los costes
    cost["calls"] += 1
    cost["prompt_tokens"] += reply["prompt_tokens"] or 0
    cost["completion_tokens"] += reply.get("completion_tokens") or 0
    cost["latency"] += reply["latency"]


class Mem0Memory(Memory):
    name = "mem0"

    def __init__(self, extract_prompt: str = "mem0_extract.txt"):
        self.embedder = Embedder(model=EMBED_MODEL, window_size=EMBED_NUM_CTX, num_gpu=EMBED_NUM_GPU)
        self.llm = Client(model=READER_MODEL, window_size=READER_NUM_CTX, temperature=0.0, think=False, timeout=1800)
        # sobre lme el prompt de extracción sale de: https://github.com/mem0ai/mem0/blob/94c3fe9f238f3dbf29c9ce98643bd71eb13077cd/mem0/configs/prompts.py#L15-L60
        # sobre las noticias se crea una versión específica para esta tarea.
        self.extract_prompt = (PROMPTS_DIR / extract_prompt).read_text(encoding="utf-8")
        # origen del prompt de actualización: https://github.com/mem0ai/mem0/blob/94c3fe9f238f3dbf29c9ce98643bd71eb13077cd/mem0/configs/prompts.py#L176-L324
        self.update_prompt = (PROMPTS_DIR / "mem0_update.txt").read_text(encoding="utf-8")
        self.db = VectorDB()

    def ask(self, prompt: str, schema: dict, cost: dict) -> dict | None:
        reply = self.llm.chat([{"role": "user", "content": prompt}], schema=schema)
        add_cost(cost, reply)
        try:
            return json.loads(reply["content"])
        except json.JSONDecodeError:
            # respuesta cortada (p. ej. al llenar la ventana).
            # se cuenta y se devuelve None
            print("JSON inválido:", reply["content"][:200])
            cost["json_errors"] = cost.get("json_errors", 0) + 1
            return None

    def embed(self, texts: list[str], cost: dict):
        reply = self.embedder.embed(texts)
        add_cost(cost, reply)
        return reply["vectors"]

    def write(self, items: list[dict]) -> dict:
        cost = new_cost()
        # aquí separo en batches grandes para lograr terminar mem0 antes de la entrega del TFM
        # de lo contrario puede que no pueda incluirlo es un punto negativo que tengo debido al
        # volumen de trabajo de este TFM
        for batch in make_batches(split_long(items)):
            # por cada batch extraigo y actualizo hechos
            self.add(batch, cost)
        return cost

    def add(self, batch: list[dict], cost: dict):
        """Extrae los hechos del lote y los incorpora uno a uno"""
        date = batch[0]["available_at"][:10]
        item_ids = [item["id"] for item in batch]
        prompt = self.extract_prompt.replace("{date}", date)   # {date} solo está en el prompt de LongMemEval
        news = "\n\n".join(format_item(item) for item in batch)

        answer = self.ask(prompt + "\n\n" + news, FACTS, cost)
        if answer is None:
            # la respuesta se ha cortado (no cabe en la ventana o el modelo
            # no para de hablar) así que se repite con cada mitad
            if len(batch) == 1:
                # una sola noticia: se parte su texto entre párrafos
                size = len(batch[0]["text"]) // 2
                if size < MAX_PARAGRAPH:
                    # con menos de 8.000 caracteres sobra espacio para responder: lo más probable
                    # es que el modelo genere sin parar, así que no se sigue partiendo
                    print("Texto perdido:", batch[0]["title"])
                    return
                batch = split_long(batch, size)
            half = len(batch) // 2
            self.add(batch[:half], cost)
            self.add(batch[half:], cost)
            return
        facts = answer["facts"]

        if facts:
            # los vectores de los hechos no dependen de la memoria: una sola llamada
            vectors = self.embed([DOCUMENT + fact for fact in facts], cost)
            for fact, vector in zip(facts, vectors):
                self.update(fact, vector, date, item_ids, cost)

    def update(self, fact: str, vector, date: str, item_ids: list[str], cost: dict):
        """Un hecho: buscar los recuerdos parecidos, que el modelo decida y aplicar.
        UPDATE se aplica como borrar el recuerdo viejo y añadir el nuevo.
        """
        # ids 0, 1, 2... en vez de posiciones
        # para que el modelo no invente ids
        positions = {}   # id -> posición en la base
        old = []
        for k, (position, record, similarity) in enumerate(self.db.search(vector)[:TOP_S]):
            positions[str(k)] = position
            old.append({"id": str(k), "text": record["text"]})
        
        answer = self.ask(update_message(self.update_prompt, old, fact), EVENTS, cost)
        if answer is None:
            return   # respuesta cortada: el hecho no cambia la memoria
        events = answer["memory"]

        gone, texts = [], []
        for event in events:
            cost[event["event"]] = cost.get(event["event"], 0) + 1   # ADD, UPDATE, DELETE y NONE por día
            # OJO: un id inventado no borra nada
            if event["event"] in ("UPDATE", "DELETE") and event["id"] in positions:
                # anoto lo que se updatea o se borra para borrarlo después
                gone.append(positions[event["id"]])
                # print(event["event"], "|", self.db.get(positions[event["id"]])["text"], "->", event["text"])
            if event["event"] in ("ADD", "UPDATE"):
                texts.append(event["text"])

        self.db.remove(gone)
        if texts:   # al final de la base, que así sigue ordenada por fecha
            new_vectors = self.embed([DOCUMENT + text for text in texts], cost)
            for text, new_vector in zip(texts, new_vectors):
                self.db.add({"text": text, "date": date, "item_ids": item_ids}, new_vector)

    def read(self, query: str, question_id: str, limit: int) -> dict:
        """Como en rag, pero cada recuerdo se muestra con su fecha y puede venir de varias noticias."""
        cost = new_cost()
        vector = self.embed([QUERY + query], cost)[0]
        t0 = time.perf_counter()
        
        candidates = []
        for position, memory, similarity in self.db.search(vector):
            candidates.append((position, f"[{memory['date']}] {memory['text']}"))
        
        chosen = fit(candidates, limit)
        chosen.sort()   # por posición, que es también por fecha
        cost["latency"] += time.perf_counter() - t0
        item_ids = []
        for position, text in chosen:
            for item_id in self.db.get(position)["item_ids"]:
                if item_id not in item_ids:
                    item_ids.append(item_id)
        return {"context": "\n".join(text for position, text in chosen), "item_ids": item_ids, "cost": cost}

    def get_state(self):
        # solo los recuerdos (con sus vectores)
        # el cliente y los prompts se crean en __init__
        return self.db.entries

    def set_state(self, state) -> None:
        self.db.entries = state