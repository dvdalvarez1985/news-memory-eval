import json
import urllib.request
import time, urllib.error


def fetch_json(url: str, intentos:int = 4):
    for i in range(intentos):
        try:
            res = urllib.request.Request(url, headers={"User-Agent": "tfm-uoc-memoria"})
            with urllib.request.urlopen(res, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (404, 410) or i == intentos - 1:
                print(f"Error HTTP {e.code} al intentar acceder a {url}")
                raise
        except (urllib.error.URLError, TimeoutError):
            if i == intentos - 1:
                print(f"Error de red o timeout al intentar acceder a {url}")
                raise
        time.sleep(5 * (i + 1))

    print(f"No se pudo acceder a {url} después de {intentos} intentos.")
        