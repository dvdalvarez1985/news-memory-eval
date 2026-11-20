def words(text: str) -> str:
    """Minúsculas y solo letras, números y guiones, con espacios a los lados."""
    chars = []
    for char in text.lower():
        if char.isalnum() or char == "-":
            chars.append(char)
        else:
            chars.append(" ")
    return " " + " ".join("".join(chars).split()) + " "


def mentions(text: str, names: list[str]) -> bool:
    """True si el texto contiene alguno de los nombres como palabras completas.

    Un nombre de una sola palabra (un apellido) solo cuenta si es toda la
    respuesta, para que «Shaco Pollard» no valga por Luke Pollard.
    """
    reply = words(text)
    for name in names:
        name_words = words(name)
        if len(name_words.split()) == 1:
            if reply == name_words:
                return True
        elif name_words in reply:
            return True
    return False


def classify(question_type: str, answer: str, answer_variants: list[str], previous_values: list[str], llm_reply: str) -> str:
    """correct, stale, wrong, abstained o unclassifiable."""
    if words(llm_reply).strip() == "unknown":
        return "abstained"
    if question_type == "novelty":
        # Solo vale «yes» o «no» sin nada más (se ignoran mayúsculas y puntuación).
        # Una respuesta con explicación puede contradecirse, así que va a revisión.
        reply = words(llm_reply).strip()
        if reply == "yes" or reply == "no":
            return "correct" if reply == answer else "wrong"
        return "unclassifiable"
    # en la pregunta se indica el valor actual y los anteriores,
    # y la respuesta puede ser cualquiera de ellos. No es la mejor forma de evaluar,
    # pero es lo que hay.
    current = mentions(llm_reply, [answer] + answer_variants)
    previous = mentions(llm_reply, previous_values)
    if current and previous:
        return "unclassifiable"
    if current:
        return "correct"
    if previous:
        return "stale"
    return "wrong"
