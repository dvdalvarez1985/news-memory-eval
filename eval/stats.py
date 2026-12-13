import csv

from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests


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
        condition_stats[condition] = {"accuracy": 0, "test": [], "ic": (0, 0), "total": 0, "correct": 0}
        # ids que no fueron respondidas correctamente sin memoria
        for question_id in unknown_news:
            row = news[condition][question_id]
            condition_stats[condition]["total"] += 1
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
        p_value, only_a, only_b = calc_mcnemar(condition_stats[a]["test"], condition_stats[b]["test"])
        pvalues.append(p_value)
        print(f"Comparación entre {a} y {b}: p-value = {p_value:.2g}")
        print(f"  - {a} solo: {only_a}, {b} solo: {only_b}")
    # Aplicar corrección de múltiples comparaciones
    _, p_adjusted, _, _ = multipletests(pvalues, alpha=0.05, method='holm')
    print("\nComparaciones corregidas:")
    for (pair, p_value) in zip(MAIN_TEST_PAIRS, p_adjusted):
        a, b = pair
        print(f"Comparación entre {a} y {b}: p-value ajustado = {p_value:.2g}")



if __name__ == "__main__":
    main()