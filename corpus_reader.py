import json

from paths import CORPUS_PATH

def load():
    with CORPUS_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]