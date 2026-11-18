# https://github.com/openai/openai-python
# https://docs.ollama.com/api/openai-compatibility
# descarté el uso de la librería de openai directamente para
# poder controlar tamaño de ventana desde el código
import time
from typing import Any

from ollama import Client as Ollama

# https://docs.ollama.com/context-length
# https://docs.ollama.com/faq#how-can-i-specify-the-context-window-size
# When using the API, specify the num_ctx parameter:
'''curl http://localhost:11434/api/generate -d '{
  "model": "llama3.2",
  "prompt": "Why is the sky blue?",
  "options": {
    "num_ctx": 4096
  }
}'''
# para lograr lo anterior hay que utilizar la librería de Ollama directamente

class Client:
    def __init__(self, api_url: str = 'http://localhost:11434', model: str = 'gemma4:e4b',
                window_size: int = 8192, temperature: float = 0.0, think: bool | str  = False,
                max_retries: int = 3, timeout: float = 600):
        self._api = Ollama(host=api_url, timeout=timeout)
        self._model = model
        self._window_size = window_size
        self._temperature = temperature
        self._think = think
        self._max_retries = max_retries

    def chat(self, msgs: list[dict[str, Any]], schema: dict[str, Any] | None = None) -> dict[str, Any]:
        """Envía una conversación al modelo y devuelve su respuesta con métricas de uso.

        Args:
            msgs: Mensajes de la conversación en el formato de chat de Ollama. Cada
                uno es un dict con "role" y "content".
            schema: Esquema JSON que obliga al modelo a responder con
                esa estructura. Con None, la respuesta  es texto libre.

        Returns:
            Dict con estas claves.
            - content: texto de la respuesta, sin espacios al principio ni al final.
            - latency: segundos que tardó la llamada que tuvo éxito (sin contar los
              reintentos anteriores).
            - load_duration: segundos que tardó en cargar el modelo (0 si ya estaba
              cargado o si es un modelo en la nube). Esto no se contabiliza en latency.
            - prompt_tokens: tokens de entrada.
            - completion_tokens: tokens generados.
            - total_tokens: suma de los dos anteriores.
            - truncated: True si la entrada ocupa el 95 % de la ventana o más (posible recorte)
        """
        options: dict[str, Any] = {
            "num_ctx": self._window_size,  # fija la ventana en cada llamada
            "temperature": self._temperature,  # se debe fijar la temperatura para reproducibilidad
            "seed": 0,  # fijo la semilla para reproducibilidad como me pidió el tutor
            }

        t0 = 0
        r: Any | None = None
        # Reintentos con espera creciente: 2, 4, 8 segundos.
        for attempt in range(1, self._max_retries + 2):
            t0 = time.perf_counter()
            try:
                api: Any = self._api
                r = api.chat(model=self._model, messages=msgs, stream=False,
                                  format=schema, think=self._think, options=options)
                break
            except Exception as e:
                print(f"Attempt {attempt} failed: {e}")
                status = getattr(e, "status_code", None)   # None si es un fallo de red
                if attempt > self._max_retries or (status is not None and status not in (429, 500, 502, 503, 504)):
                    raise
                time.sleep(2 ** attempt)
        if r is None:
            raise RuntimeError("No response received from model")

        load_duration = (r.load_duration or 0) / 1e9

        latency = time.perf_counter() - t0 - load_duration

        truncated = bool(r.prompt_eval_count and r.prompt_eval_count >= int(0.95 * self._window_size))

        total_tokens = (r.prompt_eval_count or 0) + (r.eval_count or 0)
        
        result: dict[str, Any] = {
            "content": (r.message.content or "").strip(),
            "latency": latency,
            "load_duration": load_duration,
            "prompt_tokens": r.prompt_eval_count,
            "completion_tokens": r.eval_count,
            "total_tokens": total_tokens,
            "truncated": truncated
        }

        return result


if __name__ == "__main__":
    client = Client()
    msgs = [
        {"role": "system", "content": "Eres un asistente útil."},
        {"role": "user", "content": "Escribe un haiku sobre la inteligencia artificial."},
    ]
    print(client.chat(msgs))