def oracle_context(question: dict, items: dict) -> str:
    """Los pasajes de evidencia disponibles antes de la fecha de la pregunta, con su fecha y título."""
    blocks = []
    for evidence in question["evidence"]:
        item = items[evidence["item_id"]]
        if item["available_at"] < question["question_date"]:   # antes de las 00:00 UTC de ese día
            blocks.append(f"[{item['available_at'][:10]}] {item['title']}\n{evidence['passage']}")
    return "\n\n".join(blocks)
