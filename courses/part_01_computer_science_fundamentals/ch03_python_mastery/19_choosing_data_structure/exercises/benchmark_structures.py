"""Comparaison de performance (list vs set) et choix de structure de données."""

import time


def benchmark_membership(n_items: int, targets: list[int]) -> tuple[float, float]:
    """Compare le temps de recherche d'appartenance dans une list vs un set."""
    data_list = list(range(n_items))
    data_set = set(data_list)

    start = time.perf_counter()
    list_hits = sum(1 for target in targets if target in data_list)
    list_time = time.perf_counter() - start

    start = time.perf_counter()
    set_hits = sum(1 for target in targets if target in data_set)
    set_time = time.perf_counter() - start

    assert list_hits == set_hits
    return list_time, set_time


def main() -> None:
    # 1. Benchmark : 1 000 recherches dans 50 000 identifiants
    n_items = 50_000
    queries = list(range(49_500, 50_500))  # 500 présents + 500 absents
    list_s, set_s = benchmark_membership(n_items, queries)

    print(f"Recherche de {len(queries)} clés dans {n_items} éléments :")
    print(f"  - list (O(n)) : {list_s * 1000:7.2f} ms")
    print(f"  - set  (O(1)) : {set_s * 1000:7.4f} ms")
    if set_s > 0:
        print(f"  - Accélération approximative : x{list_s / set_s:.0f}")

    # 2. Combiner les 4 structures pour le bon rôle dans un pipeline ML
    experiment = {
        "feature_names": ["age", "income", "tenure"],        # list : ordre + modifiable
        "split_ratios": (0.7, 0.15, 0.15),                   # tuple : fixe, immuable
        "hyperparams": {"lr": 0.01, "epochs": 20},           # dict : accès par clé
        "excluded_ids": {9001, 9002, 9005},                  # set : unicité + O(1)
    }
    print("\nStructure d'expérience bien typée :")
    for key, value in experiment.items():
        print(f"  - {key:<14} ({type(value).__name__:<5}) -> {value}")


if __name__ == "__main__":
    main()
