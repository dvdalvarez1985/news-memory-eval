import csv
from collections import Counter

from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
import scipy.stats as stats
import numpy as np


from paths import RESULTS_DIR


MAIN_TEST_PAIRS = [("recent", "rag"), ("recent", "mem0"), ("rag", "mem0")]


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


def main():
    news = read_scores("final")
    reference = news["no_memory"]
    news_all = sorted(reference)
    # ids de las preguntas que fueron respondidas correctamente sin memoria
    known = [i for i in news_all if reference[i]["known_without_memory"] == "1"]
    # ids que no fueron respondidas correctamente sin memoria (no_memory)
    unknown_news = [i for i in news_all if i not in known]

    # Calcular estadísticas por condición en prueba principal
    print("Estadísticas por condición en prueba principal:")
    condition_stats = {}
    for condition in news:
        condition_stats[condition] = {"accuracy": 0, "test": [], "ic": (0, 0), "total": 0, "correct": 0, "facts": []}
        # ids que no fueron respondidas correctamente sin memoria
        for question_id in unknown_news:
            row = news[condition][question_id]
            condition_stats[condition]["total"] += 1
            condition_stats[condition]["facts"].append(reference[question_id]["fact_id"])
            if row["label"] == "correct":
                condition_stats[condition]["correct"] += 1
                condition_stats[condition]["test"].append(1)
            else:
                condition_stats[condition]["test"].append(0)
        condition_stats[condition]["ic"] = calc_wilson(condition_stats[condition]["correct"], condition_stats[condition]["total"])
        condition_stats[condition]["accuracy"] = condition_stats[condition]["correct"] / condition_stats[condition]["total"]
        print(f"Condition: {condition}, Accuracy: {condition_stats[condition]['accuracy']:.2%}, Intervalo de Confianza: {condition_stats[condition]['ic'][0]:.2%} - {condition_stats[condition]['ic'][1]:.2%}")

    print("\nComparaciones entre condiciones:")
    pvalues = []
    for pair in MAIN_TEST_PAIRS:
        a, b = pair
        a_hits, b_hits, totals = group_by_fact(condition_stats[a]["test"], condition_stats[b]["test"], condition_stats[a]["facts"])
        p_permutation = calc_permutation(a_hits, b_hits)
        pvalues.append(p_permutation)
        low, high = calc_bootstrap(a_hits, b_hits, totals)
        print(f"Comparación entre {a} y {b}:")
        print(f"- permutación por cargo: p-value = {p_permutation:.2g}")
        print(f"- bootstrap por cargo: {100 * low:+.1f} a {100 * high:+.1f} puntos")
        difference = accuracy_difference(a_hits, b_hits, totals)
        print(f"- diferencia: {100 * difference:+.1f} puntos")
        
        # McNemar supone preguntas independientes y las de un mismo cargo no lo son
        # Por eso se da solo como referencia y en Holm entra la permutación por cargo
        p_mcnemar, only_a, only_b = calc_mcnemar(condition_stats[a]["test"], condition_stats[b]["test"])
        print(f"- solo {a}: {only_a}, solo {b}: {only_b}, McNemar: p = {p_mcnemar:.2g}")

    _, p_adjusted, _, _ = multipletests(pvalues, alpha=0.05, method="holm")
    print("Valor p de la permutación con Holm:")
    for (a, b), p_value in zip(MAIN_TEST_PAIRS, p_adjusted):
        print(f"- {a} y {b}: p = {p_value:.2g}")

    # Reparto de fallos con las 193 preguntas 
    # quitando las 11 que fueron respondidas correctamente sin memoria
    print("\nReparto de los fallos:")
    for condition in news:
        labels = Counter(news[condition][i]["label"] for i in unknown_news)
        print(f"- {condition}: desactualizada {labels['stale']}, errónea {labels['wrong']}, abstención {labels['abstained']}")



if __name__ == "__main__":
    main()