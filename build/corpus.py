"""
python -m build.corpus
"""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from paths import CORPUS_STEP_DIR, NEWS_DIR, CONTENT_DIR, CORPUS_PATH, CORPUS_MANUAL_REMOVALS_PATH , CORPUS_REMOVED_PATH

from settings import WINDOW_END


def normalize(s: str) -> str:
    """Iguala comillas tipográficas y espacios dentro de cada línea. Conserva los párrafos."""
    s = s.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    lines = [" ".join(line.split()) for line in s.splitlines()]
    return "\n".join(line for line in lines if line)

def load_manual_removals() -> dict[str, str]:
    """Lee las eliminaciones manuales desde JSON."""
    if not CORPUS_MANUAL_REMOVALS_PATH .exists():
        return {}

    data = json.loads(CORPUS_MANUAL_REMOVALS_PATH .read_text(encoding="utf-8"))

    removals = {}

    for row in data:
        remove = row.get("remove", False)

        if remove:
            removals[row["id"]] = str(row.get("reason", "")).strip()

    return removals


def parse_date(value: str) -> datetime:
    return datetime.fromisoformat(value)


def to_utc(value: datetime) -> str:
    # En UTC, para que ordenar las fechas como texto sea correcto.
    return value.astimezone(timezone.utc).isoformat()


def text_hash(text: str) -> str:
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_news() -> list[dict]:
    rows = []
    for path in sorted(NEWS_DIR.glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def load_failed() -> list[dict]:
    failed = []
    for path in sorted(CONTENT_DIR.glob("*_failed.json")):
        failed += json.loads(path.read_text(encoding="utf-8"))
    return failed


def main():
    items = load_news()
    removed = []  # filas de removed.csv

    # 1. Fecha de disponibilidad y normalización del texto.
    for p in items:
        # Lo mejor es normalizar al inicio de todo
        p["title"] = normalize(p["title"])
        p["text"] = normalize(p["text"])
        # normalizamos las fechas también
        published = parse_date(p["published_at"])
        updated = parse_date(p["updated_at"])
        # Cuando avancé en la generación del dataset me dí cuenta
        # que es mejor usar UTC para todo aunque pueda parecer que
        # cambien un poco las fechas si se lee el artículo original.
        p["published_at"] = to_utc(published)
        p["updated_at"] = to_utc(updated)
        p["available_at"] = to_utc(updated if updated != published else published)


    # 2a. Eliminaciones manuales.
    manual = load_manual_removals()
    for p in items:
        if p["id"] in manual:
            removed.append({"removed_id": p["id"], "kept_id": "",
                            "reason": "manual: " + manual[p["id"]],
                            "url": p["url"], "title": p["title"]})
    items = [p for p in items if p["id"] not in manual]

    # 2b. Duplicados por texto: se conserva la más temprana (y, si empatan, el id menor).
    groups: dict[str, list[dict]] = {}
    for p in items:
        groups.setdefault(text_hash(p["text"]), []).append(p)
    kept = []
    for group in groups.values():
        group.sort(key=lambda p: (p["available_at"], p["id"]))
        # sólo tomo el primero del grupo
        kept.append(group[0])
        # los demás se eliminan
        for dup in group[1:]:
            removed.append({"removed_id": dup["id"], "kept_id": group[0]["id"],
                            "reason": "duplicate_text",
                            "url": dup["url"], "title": dup["title"]})
    items = kept

    # 2c. Mismo título y fecha con texto distinto: no se borran, se muestran para decidir.
    by_title: dict[tuple, list[dict]] = {}
    for p in items:
        by_title.setdefault((p["title"], p["published_at"][:10]), []).append(p)
    for (title, day), group in by_title.items():
        if len(group) > 1:
            print(f"REVISAR {day} «{title}»")
            for p in group:
                print(f"    {p['id']}  {len(p['text'])} caracteres  {p['url']}")

    # 3. Publicaciones que solo estarían disponibles después del periodo.
    window_end = to_utc(WINDOW_END)
    for p in items:
        if p["available_at"] >= window_end:
            removed.append({"removed_id": p["id"], "kept_id": "",
                            "reason": "available_after_window",
                            "url": p["url"], "title": p["title"]})
    items = [p for p in items if p["available_at"] < window_end]

    # 4. Escritura.
    items.sort(key=lambda p: (p["available_at"], p["id"]))
    with CORPUS_PATH.open("w", encoding="utf-8", newline="\n") as f:
        for p in items:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    
    CORPUS_STEP_DIR.mkdir(parents=True, exist_ok=True)
    with CORPUS_REMOVED_PATH.open("w", encoding="utf-8") as f:
        json.dump(removed, f, ensure_ascii=False, indent=2)

    reasons: dict[str, int] = {}
    for r in removed:
        key = r["reason"].split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1

    failed = load_failed()

    print(f"Eliminadas por motivo: {reasons}")
    print(f"Descargas fallidas declaradas: {len(failed)}")


if __name__ == "__main__":
    main()
