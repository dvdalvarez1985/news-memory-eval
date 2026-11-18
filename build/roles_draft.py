"""
python -m build.roles_draft
"""
import json

from paths import EVIDENCE_DIR, REGISTRY_ROLES_PATH
from settings import RUN

rows = json.loads((EVIDENCE_DIR / RUN / "evidence_reviewed.json").read_text(encoding="utf-8"))

roles = {}
if REGISTRY_ROLES_PATH.exists():
    roles = json.loads(REGISTRY_ROLES_PATH.read_text(encoding="utf-8"))

added = 0
for row in rows:
    if row["role"] not in roles:
        roles[row["role"]] = row["role"]
        added += 1

REGISTRY_ROLES_PATH.parent.mkdir(parents=True, exist_ok=True)
REGISTRY_ROLES_PATH.write_text(json.dumps(roles, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{added} cargos nuevos, {len(roles)} en total. Escrito {REGISTRY_ROLES_PATH}")
