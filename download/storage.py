import json
from pathlib import Path

# save_json(), read_jsonl(), append_jsonl()

def read_jsonl(file_path: Path) -> list[dict[str, str]]:
    if not file_path.exists():
        return []
    with file_path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def save_json(name: str, parts: list[dict[str, str]], download_path: Path) -> None:
    download_path.mkdir(exist_ok=True, parents=True)
    ruta = download_path / f"{name}.json"
    ruta.write_text(json.dumps(parts, ensure_ascii=False, indent=1), encoding="utf-8")

def append_jsonl(file_path: Path, record: dict[str, str]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")