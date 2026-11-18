"""
python -m build.registry
"""
import json

from paths import EVIDENCE_DIR, REGISTRY_DIR, REGISTRY_NAMES_PATH, REGISTRY_ROLES_PATH
from settings import RUN


def make_fact_id(role: str) -> str:
    """'Secretary of State for Education' -> 'secretary-of-state-for-education'."""
    chars = []
    for char in role.lower():
        if char.isalnum():
            chars.append(char)
        else:
            chars.append(" ")
    return "-".join("".join(chars).split())


def main():
    rows = json.loads((EVIDENCE_DIR / RUN / "evidence_reviewed.json").read_text(encoding="utf-8"))
    names = json.loads(REGISTRY_NAMES_PATH.read_text(encoding="utf-8"))
    roles = json.loads(REGISTRY_ROLES_PATH.read_text(encoding="utf-8"))

    # Las filas ya vienen agrupadas por cargo y en el orden de los tramos.
    facts = {}
    for row in rows:
        role = row["role"]
        if role not in facts:
            # role es el nombre formal de GOV.UK y sirve de identificador.
            # role_name es el nombre habitual, el que se usa al preguntar.
            facts[role] = {"fact_id": make_fact_id(role), "role": role,
                            "role_name": roles[role], "holders": []}
        person = row["person"]
        facts[role]["holders"].append({
            "person": person,
            "name": names[person]["name"],
            "variants": names[person]["variants"],
            "known_from": row["evidence"]["available_at"],
            "last_seen": row["to"],
            "evidence": {
                "item_id": row["evidence"]["item_id"],
                "passage": row["evidence"]["passage"],
                "url": row["evidence"]["url"],
            },
        })

    registry = list(facts.values())

    out_dir = REGISTRY_DIR / RUN
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "registry.json").open("w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)

    changes = sum(len(fact["holders"]) - 1 for fact in registry)
    print(f"{len(registry)} cargos, {changes} cambios. Escrito {out_dir / 'registry.json'}")


if __name__ == "__main__":
    main()