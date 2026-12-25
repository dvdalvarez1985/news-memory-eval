import csv
import json
from collections import Counter

from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
import scipy.stats as stats
import numpy as np

from eval.score import read_jsonl
from paths import RESULTS_DIR, EVIDENCE_DIR


MAIN_TEST_PAIRS = [("recent", "rag"), ("recent", "mem0"), ("rag", "mem0")]
ABLATION_PAIRS = [("mem0", "mem0_add"), ("rag", "mem0_add")]
END_PAIRS = [("rag", "mem0"), ("rag", "mem0_equal"), ("mem0", "mem0_equal")]


def read_scores(run: str) -> dict[str, dict[str, dict]]:
    """condición -> question_id -> fila de scores.csv"""
    scores = {}
    with (RESULTS_DIR / run / "scores.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            scores.setdefault(row["condition"], {})[row["question_id"]] = row
    return scores


def calc_mcnemar(a_test: list[int], b_test: list[int]) -> tuple[float, int, int]:
    '''
    Calculate the p-value for McNemar's test given two binary classification results.

    returns a tuple (p-value, a only, b only) where:
    - p-value: the p-value from McNemar's test
    - a only: number of questions only correctly classified by a
    - b only: number of questions only correctly classified by b
    '''

    # Tabla de contingencia
    table = [
        [
            sum(a == 1 and b == 1 for a, b in zip(a_test, b_test)),
            sum(a == 1 and b == 0 for a, b in zip(a_test, b_test))
        ],
        [
            sum(a == 0 and b == 1 for a, b in zip(a_test, b_test)),
            sum(a == 0 and b == 0 for a, b in zip(a_test, b_test))
        ]
    ]

    return (mcnemar(table=table, exact=True).pvalue, table[0][1], table[1][0])  # p-value, a only, b only


def calc_wilson(k: int, n: int) -> tuple[float, float]:
    '''
    Compute the Wilson score interval for a binomial proportion.
    k: number of successes
    n: number of trials
    Returns a tuple (lower_bound, upper_bound) representing the confidence interval.
    https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html#statsmodels.stats.proportion.proportion_confint
    https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval
    '''
    lower, upper = proportion_confint(
        count=k,
        nobs=n,
        alpha=0.05,
        method="wilson"
        )
    return lower, upper


def group_by_fact(a_test: list[int], b_test: list[int], facts: list[str]) -> tuple[list[int], list[int], list[int]]:
    '''
    Aciertos de a, aciertos de b y número de preguntas de cada cargo.
    '''
    a_hits, b_hits, totals = {}, {}, {}
    for a, b, fact in zip(a_test, b_test, facts):
        a_hits[fact] = a_hits.get(fact, 0) + a
        b_hits[fact] = b_hits.get(fact, 0) + b
        totals[fact] = totals.get(fact, 0) + 1
    return list(a_hits.values()), list(b_hits.values()), list(totals.values())


def hits_difference(a_hits, b_hits, axis=-1):
    # scipy pasa muchas repeticiones a la vez, y axis le dice en qué dirección sumar
    return np.sum(b_hits, axis=axis) - np.sum(a_hits, axis=axis)


# https://jillxoreilly.github.io/StatsCourseBook_2025/3.1_PermutationTest/3.1.7_permutation_paired.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
def calc_permutation(a_hits: list[int], b_hits: list[int]) -> float:
    '''
    Valor p de la permutación por cargo.
    '''
    # samples intercambia a y b dentro de cada cargo.
    result = stats.permutation_test((a_hits, b_hits), hits_difference, permutation_type="samples",
                                    n_resamples=100000, rng=0)
    return result.pvalue


def accuracy_difference(a_hits, b_hits, totals, axis=-1):
    '''
    Diferencia de exactitud b - a
    '''
    return (np.sum(b_hits, axis=axis) - np.sum(a_hits, axis=axis)) / np.sum(totals, axis=axis)


def calc_bootstrap(a_hits: list[int], b_hits: list[int], totals: list[int]) -> tuple[float, float]:
    '''
    Intervalo al 95 % de la diferencia de exactitud b - a
    '''
    # paired=True garantiza que el mismo sorteo se aplique a las tres listas.
    result = stats.bootstrap((a_hits, b_hits, totals), accuracy_difference, paired=True, n_resamples=10000,
                             confidence_level=0.95, method="percentile", rng=0)
    return result.confidence_interval.low, result.confidence_interval.high


def print_holm(names: list[str], pvalues: list[float]):
    '''
    Corrige con Holm los valores p de una familia.
    names dice a qué prueba corresponde cada uno.
    '''
    _, p_adjusted, _, _ = multipletests(pvalues, alpha=0.05, method="holm")
    for name, p_value in zip(names, p_adjusted):
        print(f"- {name}: p = {p_value:.2g}")


def calc_conditions(scores: dict, ids: list[str]) -> dict[str, list[int]]:
    '''
    Imprime la exactitud de cada condición con su intervalo de Wilson.
    Devuelve condición -> lista de aciertos (1 o 0) en el orden de ids.
    '''
    tests = {}
    for condition in scores:
        test = [1 if scores[condition][i]["label"] == "correct" else 0 for i in ids]
        low, high = calc_wilson(sum(test), len(test))
        print(f"- {condition}: {sum(test)}/{len(test)}, {sum(test) / len(test):.1%} [{low:.1%}, {high:.1%}]")
        tests[condition] = test
    return tests

def compare_by_fact(tests: dict, pairs: list[tuple], facts: list[str]) -> list[float]:
    '''
    Compara cada par en noticias. Devuelve los valores p de la permutación por cargo.
    '''
    pvalues = []
    for a, b in pairs:
        a_hits, b_hits, totals = group_by_fact(tests[a], tests[b], facts)
        p_permutation = calc_permutation(a_hits, b_hits)
        low, high = calc_bootstrap(a_hits, b_hits, totals)
        difference = accuracy_difference(a_hits, b_hits, totals)
        # McNemar supone preguntas independientes y las de un mismo cargo no lo son.
        # Por eso se da solo como referencia y en Holm entra la permutación por cargo.
        p_mcnemar, only_a, only_b = calc_mcnemar(tests[a], tests[b])
        pvalues.append(p_permutation)
        print(f"Comparación entre {a} y {b}:")
        print(f"- diferencia: {100 * difference:+.1f} puntos porcentuales [{100 * low:+.1f}, {100 * high:+.1f}]")
        print(f"- solo {a}: {only_a}, solo {b}: {only_b}")
        print(f"- permutación por cargo: p = {p_permutation:.2g} (McNemar: p = {p_mcnemar:.2g})")
    return pvalues


def compare_by_question(tests: dict, pairs: list[tuple]) -> list[float]:
    '''
    Compara cada par y devuelve los valores p de McNemar.
    '''
    pvalues = []
    for a, b in pairs:
        p_mcnemar, only_a, only_b = calc_mcnemar(tests[a], tests[b])
        difference = (sum(tests[b]) - sum(tests[a])) / len(tests[a])
        pvalues.append(p_mcnemar)
        print(f"Comparación entre {a} y {b}:")
        print(f"- diferencia: {100 * difference:+.1f} puntos porcentuales")
        print(f"- solo {a}: {only_a}, solo {b}: {only_b}")
        print(f"- McNemar: p = {p_mcnemar:.2g}")
    return pvalues


def read_tokens(run: str) -> dict[str, dict[str, dict]]:
    '''
    condición -> medida -> fila de tokens.csv (lo escribe eval/tokens.py)
    '''
    tokens = {}
    with (RESULTS_DIR / run / "tokens.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tokens.setdefault(row["condition"], {})[row["measure"]] = row
    return tokens


def print_tokens(run: str):
    '''
    Imprime lo que recibe el lector en cada estrategia (medianas) y la diferencia con rag.
    '''
    tokens = read_tokens(run)
    rag_tokens = float(tokens["rag"]["prompt_tokens"]["median"])
    rag_chars = float(tokens["rag"]["contexto_car"]["median"])
    for condition in tokens:
        # los controles no entregan una memoria
        if condition in ("no_memory", "oracle"):
            continue
        prompt = tokens[condition]["prompt_tokens"]
        median = float(prompt["median"])
        chars = float(tokens[condition]["contexto_car"]["median"])
        chars_per_token = float(tokens[condition]["car_por_token"]["median"])
        print(f"- {condition} ({prompt['n']} preguntas, {prompt['truncated']} truncadas):")
        print(f"  tokens del prompt: {median:.1f} [{float(prompt['q1']):.0f}, {float(prompt['q3']):.0f}], {median / rag_tokens - 1:+.1%} respecto a rag")
        print(f"  caracteres del contexto: {chars:.0f}, {chars / rag_chars - 1:+.1%} respecto a rag")
        print(f"  caracteres por token: {chars_per_token:.2f}")


def print_cost(run: str):
    '''
    Imprime el coste de escribir la memoria (total) y de responder (mediana por pregunta).
    '''
    for condition in ["recent", "rag", "mem0", "mem0_add", "oracle"]:
        answers = read_jsonl(RESULTS_DIR / run / f"{condition}.jsonl")
        if run == "final":
            # en noticias la memoria se escribe por días, en un fichero aparte
            writes = [row["cost"] for row in read_jsonl(RESULTS_DIR / run / f"{condition}_writes.jsonl")]
        else:
            # en LongMemEval se escribe una memoria por pregunta
            writes = [row["write_cost"] for row in answers]

        hours = sum(cost["latency"] for cost in writes) / 3600
        calls = sum(cost["calls"] for cost in writes)
        # solo mem0 y mem0_add tienen eventos, en el resto salen a 0
        events = {event: sum(cost.get(event, 0) for cost in writes) for event in ["ADD", "UPDATE", "DELETE", "NONE"]}
        read = np.median([row["memory_cost"]["latency"] for row in answers])
        reader = np.median([row["latency"] for row in answers])
        # segundos de buscar en la memoria y responder, sumando todas las preguntas
        answer_seconds = sum(row["memory_cost"]["latency"] + row["latency"] for row in answers)
        total = hours + answer_seconds / 3600

        print(f"- {condition}:")
        print(f"  escritura: {hours:.1f} h, {calls} llamadas")
        print(f"  eventos: ADD {events['ADD']}, UPDATE {events['UPDATE']}, DELETE {events['DELETE']}, NONE {events['NONE']}")
        print(f"  lectura de la memoria: {read:.2f} s, lector: {reader:.1f} s")
        print(f"  tiempo total: {total:.1f} h")


def print_checker_cost():
    '''
    Imprime el tiempo de las llamadas al comprobador de evidencias y al juez de LongMemEval.
    '''
    tries = json.loads((EVIDENCE_DIR / "final" / "tries.json").read_text(encoding="utf-8"))
    judged = []
    for path in (RESULTS_DIR / "final_lme").glob("*_judge.jsonl"):
        # las abstenciones no llaman al juez
        judged += [row for row in read_jsonl(path) if row["judge_output"]]

    for name, rows in [("comprobador de evidencias", tries), ("juez de LongMemEval", judged)]:
        minutes = sum(row["latency"] for row in rows) / 60
        print(f"- {name}: {minutes:.1f} min, {len(rows)} llamadas")


def print_end_cost():
    '''
    Imprime el coste de responder al final del periodo. La memoria es la ya escrita en noticias.
    '''
    for condition in ["rag", "mem0", "mem0_equal"]:
        answers = read_jsonl(RESULTS_DIR / "final_end" / f"{condition}.jsonl")
        read = [row["memory_cost"]["latency"] for row in answers]
        reader = [row["latency"] for row in answers]
        minutes = (sum(read) + sum(reader)) / 60
        print(f"- {condition}: lectura de la memoria {np.median(read):.2f} s, lector {np.median(reader):.1f} s, total {minutes:.1f} min")


def main():
    news = read_scores("final")
    reference = news["no_memory"]

    # se quitan las preguntas que el lector acierta sin memoria (11 de 204)
    news_ids = [i for i in sorted(reference) if reference[i]["known_without_memory"] != "1"]
    facts = [reference[i]["fact_id"] for i in news_ids]

    lme = read_scores("final_lme")
    # sin memoria no acierta ninguna, así que entran las 130
    lme_ids = sorted(lme["no_memory"])

    main_names = [f"{a} y {b}" for a, b in MAIN_TEST_PAIRS]
    ablation_names = [f"{a} y {b}" for a, b in ABLATION_PAIRS]

    print("Noticias, exactitud por condición:")
    news_tests = calc_conditions(news, news_ids)
    print("\nLongMemEval, exactitud por condición:")
    lme_tests = calc_conditions(lme, lme_ids)

    print("\n=== Familia A, noticias ===")
    p_news = compare_by_fact(news_tests, MAIN_TEST_PAIRS, facts)
    print("Valor p de la permutación con Holm:")
    print_holm(main_names, p_news)

    # En LongMemEval, cada pregunta tiene su propio historial
    # y su propia memoria, así que son independientes.
    print("\n=== Familia B, LongMemEval ===")
    p_lme = compare_by_question(lme_tests, MAIN_TEST_PAIRS)
    print("Valor p de McNemar con Holm:")
    print_holm(main_names, p_lme)

    print("\n=== Familia C, ablación ===")
    print("Noticias:")
    p_news = compare_by_fact(news_tests, ABLATION_PAIRS, facts)
    print("LongMemEval:")
    p_lme = compare_by_question(lme_tests, ABLATION_PAIRS)
    # un solo Holm sobre las cuatro pruebas
    print("Valor p con Holm:")
    names = [f"noticias, {name}" for name in ablation_names] + [f"LongMemEval, {name}" for name in ablation_names]
    print_holm(names, p_news + p_lme)

    print("\n=== Noticias las 204 preguntas ===")
    all_ids = sorted(reference)
    all_tests = calc_conditions(news, all_ids)
    facts = [reference[i]["fact_id"] for i in all_ids]
    pvalues = compare_by_fact(all_tests, MAIN_TEST_PAIRS, facts)
    print("Valor p de la permutación con Holm:")
    print_holm(main_names, pvalues)

    print("\n=== Fallos ===")
    # Reparto de fallos con las 193 preguntas 
    # quitando las 11 que fueron respondidas correctamente sin memoria
    print("\nReparto de los fallos:")
    for condition in news:
        labels = Counter(news[condition][i]["label"] for i in news_ids)
        print(f"- {condition}: desactualizada {labels['stale']}, errónea {labels['wrong']}, abstención {labels['abstained']}")

    print("\nFallos según si el nombre llegó al lector:")
    for condition in ["rag", "mem0", "mem0_add"]:
        rows = news[condition]
        failures = []
        for i in news_ids:
            if rows[i]["label"] != "correct":
                failures.append(rows[i]["name_in_context"])
        print(f"- {condition}: no llegó {failures.count('0')}, llegó y falló {failures.count('1')}, no aplica {failures.count('-1')}")


    print("\n=== Desglose por tipo de preguntas ===")
    # Noticias
    for question_type in ["novelty", "current_state", "chronology"]:
        print(f"\nNoticias, {question_type}:")
        calc_conditions(news, [i for i in news_ids if reference[i]["question_type"] == question_type])
    # LongMemEval
    for question_type in ["knowledge-update", "temporal-reasoning"]:
        print(f"\nLongMemEval, {question_type}:")
        calc_conditions(lme, [i for i in lme_ids if lme["no_memory"][i]["question_type"] == question_type])

    print("\nDesactualizadas en estado actual:")
    for condition in news:
        stale = sum(news[condition][i]["label"] == "stale" for i in news_ids
                    if reference[i]["question_type"] == "current_state")
        print(f"- {condition}: {stale}")


    print("\n=== Final del periodo ===")
    end_names = [f"{a} y {b}" for a, b in END_PAIRS]
    end = read_scores("final_end")
    end_ids = sorted(end["no_memory"])
    end_tests = calc_conditions(end, end_ids)
    for question_type in ["novelty", "chronology"]:
        print(f"\nFinal del periodo, {question_type}:")
        calc_conditions(end, [i for i in end_ids if end["no_memory"][i]["question_type"] == question_type])
    end_facts = [end["no_memory"][i]["fact_id"] for i in end_ids]
    p_end = compare_by_fact(end_tests, END_PAIRS, end_facts)
    
    print("\nValor p con Holm:")
    print_holm(end_names, p_end)

    print("\n=== Tokens y caracteres que recibe el lector ===")
    for name, run in [("Noticias", "final"), ("LongMemEval", "final_lme"), ("Final del periodo", "final_end")]:
        print(f"\n{name}:")
        print_tokens(run)

    print("\n=== Coste ===")
    for name, run in [("Noticias", "final"), ("LongMemEval", "final_lme")]:
        print(f"\n{name}:")
        print_cost(run)

    print("\nComprobador y juez:")
    print_checker_cost()

    print("\nFinal del periodo:")
    print_end_cost()



if __name__ == "__main__":
    main()