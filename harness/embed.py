"""Cliente de embeddings de Ollama, con el mismo estilo que harness.llm."""
import time

import numpy as np
from ollama import Client as Ollama, ResponseError


class Embedder:
    def __init__(self, model: str, window_size: int, num_gpu: int | None = None,
                 api_url: str = "http://localhost:11434", timeout: float = 600):
        self._api = Ollama(host=api_url, timeout=timeout)
        self._model = model
        self._options = {"num_ctx": window_size}
        if num_gpu is not None:
            self._options["num_gpu"] = num_gpu   # 0 = en CPU

    def embed(self, texts: list[str]) -> dict:
        """Vectores normalizados de texts (una fila por texto) y métricas de la llamada.

        Con truncate=False, si un texto no cabe en la ventana Ollama da error en vez
        de recortarlo sin avisar. latency no incluye la carga del modelo, como en
        harness.llm, porque con 8 GB de VRAM el lector y este modelo se alternan.
        """
        for attempt in range(1, 4):
            t0 = time.perf_counter()
            try:
                # https://huggingface.co/blog/ngxson/make-your-own-rag
                # Embedding model: A pre-trained language model that converts input
                # text into embeddings - vector representations that capture semantic
                # meaning. These vectors will be used to search for relevant
                # information in the dataset.
                r = self._api.embed(model=self._model, input=texts, truncate=False,
                                    options=self._options)
                break
            except ResponseError as e:
                # Si el proceso del modelo se cae, Ollama responde 400 con "dial tcp".
                # Un texto que no cabe también da 400, y ese no se reintenta.
                if attempt == 3 or "dial tcp" not in str(e):
                    raise
                print(f"Embedding attempt {attempt} failed: {e}")
                time.sleep(2 ** attempt)
        
        load_duration = (r.load_duration or 0) / 1e9

        latency = time.perf_counter() - t0 - load_duration

        vectors = np.array(r.embeddings, dtype=np.float32)

        # Con norma 1, el producto escalar de read es la similitud del coseno. Ollama ya
        # los devuelve así con nomic-embed-text (medido), pero su documentación 
        # https://docs.ollama.com/api/embed
        # no lo garantiza. normalizar aquí asegura que read calcula siempre el coseno.
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        return {"vectors": vectors, "prompt_tokens": r.prompt_eval_count,
                "latency": latency, "load_duration": load_duration}
