"""Recuperación con embeddings, siguiendo la estructura de
https://huggingface.co/blog/ngxson/make-your-own-rag

Cada día, write parte las noticias en fragmentos (párrafos seguidos hasta unos
CHUNK_CHARS caracteres, con el título delante), calcula sus vectores con
nomic-embed-text y los guarda en VECTOR_DB. read calcula el vector de la
pregunta, ordena los fragmentos por similitud del coseno y entrega los que caben
en el límite, ordenados por fecha.

La base de datos está en memoria. Esto es para hacer simple como en el tutorial
pero mejor usar una BD como Qdrant o pgvector para persistencia de los datos

"""
import time

import numpy as np

from eval.memory.memory import Memory, new_cost, fit
from harness.embed import Embedder
from settings import CHUNK_CHARS, EMBED_MODEL, EMBED_NUM_CTX, EMBED_NUM_GPU, MAX_PARAGRAPH


# https://huggingface.co/nomic-ai/nomic-embed-text-v1.5
DOCUMENT = "search_document: "
QUERY = "search_query: "


def split_text(text: str, size: int) -> list[str]:
    """Agrupa párrafos seguidos hasta unos size caracteres.

    size es un objetivo, no un máximo. Un párrafo más largo que size va solo en
    su fragmento, entero. Si además pasa de MAX_PARAGRAPH caracteres (solo en
    LongMemEval, con código o tablas en una línea), se corta en trozos de
    MAX_PARAGRAPH para que quepa en la ventana del modelo de embeddings.
    """
    chunks = []
    current = ""
    for paragraph in text.split("\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        pieces = []
        while len(paragraph) > MAX_PARAGRAPH:
            pieces.append(paragraph[:MAX_PARAGRAPH])
            paragraph = paragraph[MAX_PARAGRAPH:]
        pieces.append(paragraph)
        for piece in pieces:
            if current and len(current) + 1 + len(piece) > size:
                # ya no cabe el siguiente trozo y va al próximo fragmento
                chunks.append(current)
                current = ""
            if current:
                current += "\n" + piece
            else:
                current = piece
    if current:
        # si no se ha guardado lo hago antes de devolver todos los cortes
        chunks.append(current)
    return chunks


def format_chunk(chunk: dict) -> str:
    """Un fragmento con el mismo formato que las demás condiciones (fecha y título)."""
    return f"[{chunk['available_at'][:10]}] {chunk['title']}\n{chunk['text']}"


def cosine_similarity(a, b) -> float:
    """
    La del tutorial, con numpy. Embedder ya normaliza, así que el denominador vale 1.
    El coseno se calcula con numpy porque el original es muy lento
    """
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class RagMemory(Memory):
    name = "rag"

    def __init__(self):
        self.embedder = Embedder(model=EMBED_MODEL, window_size=EMBED_NUM_CTX, num_gpu=EMBED_NUM_GPU)
        # Cada elemento es una tupla (fragmento, vector), como en el tutorial. El
        # fragmento es un dict con el texto del fragmento y el id, la fecha y
        # el título de la noticia de la que sale.
        self.VECTOR_DB = []

    def write(self, items: list[dict]) -> dict:
        """Indexado: parte las noticias del día y guarda cada fragmento con su vector."""
        chunks = []
        texts = []
        for item in items:
            for text in split_text(item["text"], CHUNK_CHARS):
                chunks.append({"item_id": item["id"], "available_at": item["available_at"],
                               "title": item["title"], "text": text})
                # https://huggingface.co/nomic-ai/nomic-embed-text-v1.5#search_document
                texts.append(DOCUMENT + item["title"] + "\n" + text)
        cost = new_cost()
        if not texts:   # día sin noticias
            return cost

        # una llamada para todo el día el tutorial hace una a una las llamadas
        reply = self.embedder.embed(texts)   
        for chunk, vector in zip(chunks, reply["vectors"]):
            # VECTOR_DB (chunk, vector), con chunk = {item_id, available_at, title, text}
            self.VECTOR_DB.append((chunk, vector))
        cost["calls"] = 1
        cost["prompt_tokens"] = reply["prompt_tokens"]
        cost["latency"] = reply["latency"]
        return cost

    def retrieve(self, query_vector) -> list[tuple]:
        """Todos los fragmentos guardados, del más parecido a la pregunta al menos.

        https://huggingface.co/blog/ngxson/make-your-own-rag
        
        Devuelve tuplas (posición, fragmento, similitud). La posición es el orden
        de llegada, que sirve para devolver los elegidos por fecha.
        """
        similarities = []
        for position, (chunk, vector) in enumerate(self.VECTOR_DB):
            similarity = cosine_similarity(query_vector, vector)
            # position es importante para pasar los fragmentos al modelo lector 
            # porque VECTOR_DB crece día a día y por tanto está ordenada de noticias
            # más antiguas a noticias más recientes. Además, position es el índice del
            # fragmento en VECTOR_DB; fit solo ve (position, texto),
            # así que después sirve para volver al fragmento y sacar su item_id 
            # VECTOR_DB (chunk, vector), con chunk = {item_id, available_at, title, text}
            similarities.append((position, chunk, similarity))
        # Ordeno por similitud. notar que a diferencia del tutorial uso x[2] porque 
        # en esta tupla incluyo la position como se explicó antes
        similarities.sort(key=lambda x: x[2], reverse=True)
        # a diferencia del tutorial no devuelvo los primeros, eso lo decide fit en función
        # de la cantidad de tokens aproximados
        return similarities

    def read(self, query: str, question_id: str, limit: int) -> dict:
        """Recuperación: los fragmentos más parecidos a query que caben en limit tokens.

        question_id no se usa: la búsqueda solo depende del texto de la pregunta.
        """
        # https://huggingface.co/nomic-ai/nomic-embed-text-v1.5#search_query
        reply = self.embedder.embed([QUERY + query])
        t0 = time.perf_counter()
        similarities = self.retrieve(reply["vectors"][0])
        candidates = ((position, format_chunk(chunk)) for position, chunk, similarity in similarities)
        chosen = fit(candidates, limit)
        chosen.sort()   # por posición: al lector, de la más antigua a la más nueva
        search_latency = time.perf_counter() - t0

        texts = []
        item_ids = []
        for position, text in chosen:
            texts.append(text)
            # recupero el id de la noticia con la posición en la lista VECTOR_DB
            item_id = self.VECTOR_DB[position][0]["item_id"]
            # un mismo artículo puede aportar varios fragmentos
            # así que solo guardo los que aún no están en la lista
            if item_id not in item_ids:   
                item_ids.append(item_id)

        cost = new_cost()
        cost["calls"] = 1
        cost["prompt_tokens"] = reply["prompt_tokens"]
        cost["latency"] = reply["latency"] + search_latency   # embeber la pregunta y buscar
        return {"context": "\n\n".join(texts), "item_ids": item_ids, "cost": cost}

    def get_state(self):
        # solo guardo los fragmentos y sus vectores
        return self.VECTOR_DB

    def set_state(self, state) -> None:
        # solo cargo los fragmentos y sus vectores
        self.VECTOR_DB = state