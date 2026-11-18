"""
python -m build.names_draft
"""
import json

from paths import EVIDENCE_DIR, REGISTRY_NAMES_PATH
from settings import RUN

rows = json.loads((EVIDENCE_DIR / RUN / "evidence_reviewed.json").read_text(encoding="utf-8"))

names = {}
if REGISTRY_NAMES_PATH.exists():
    names = json.loads(REGISTRY_NAMES_PATH.read_text(encoding="utf-8"))

added = 0
for row in rows:
    person = row["person"]
    if person not in names:
        names[person] = {"name": person, "variants": []}
        added += 1

REGISTRY_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
REGISTRY_NAMES_PATH.write_text(json.dumps(names, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{added} nombres nuevos, {len(names)} en total. Escrito {REGISTRY_NAMES_PATH}")
