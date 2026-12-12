"""Démonstration de la récursivité en ingénierie ML.

1. Aplatissement récursif d'une configuration d'hyperparamètres imbriquée.
2. Prédiction récursive sur un arbre de décision représenté en dictionnaires.
3. Coût de la récursivité naïve (Fibonacci) vs version itérative.
"""

import sys
from typing import Any


def flatten_config(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Aplatit récursivement un dictionnaire imbriqué de paramètres."""
    flat: dict[str, Any] = {}
    for key, value in config.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            # Cas récursif : sous-dictionnaire plus petit
            flat.update(flatten_config(value, prefix=full_key))
        else:
            # Cas de base : valeur feuille
            flat[full_key] = value
    return flat


def predict_tree(node: dict[str, Any], sample: dict[str, float]) -> str:
    """Évalue récursivement un échantillon dans un arbre de décision."""
    # Cas de base : nœud feuille
    if "prediction" in node:
        return str(node["prediction"])

    # Cas récursif : descendre dans la branche gauche ou droite
    feature = node["feature"]
    threshold = node["threshold"]
    if sample[feature] <= threshold:
        return predict_tree(node["left"], sample)
    return predict_tree(node["right"], sample)


def fib_naive(n: int, counter: list[int]) -> int:
    """Fibonacci récursif naïf : O(2^n) appels (démonstration du coût exponentiel)."""
    counter[0] += 1
    if n <= 1:
        return n
    return fib_naive(n - 1, counter) + fib_naive(n - 2, counter)


def fib_iterative(n: int) -> int:
    """Fibonacci itératif : O(n) temps, O(1) mémoire, sans risque de RecursionError."""
    if n <= 1:
        return n
    prev, curr = 0, 1
    for _ in range(2, n + 1):
        prev, curr = curr, prev + curr
    return curr


if __name__ == "__main__":
    print(f"Limite de récursion Python par défaut : {sys.getrecursionlimit()}")

    # 1. Aplatissement d'une config ML imbriquée
    ml_config = {
        "model": {
            "type": "random_forest",
            "params": {"n_estimators": 200, "max_depth": 12},
        },
        "training": {"seed": 42, "cv_folds": 5},
    }
    print("\n=== Aplatissement récursif de configuration ===")
    for k, v in flatten_config(ml_config).items():
        print(f"  {k} = {v}")

    # 2. Inférence récursive dans un mini arbre de décision
    decision_tree = {
        "feature": "income",
        "threshold": 3000.0,
        "left": {"prediction": "risque_eleve"},
        "right": {
            "feature": "debt_ratio",
            "threshold": 0.35,
            "left": {"prediction": "risque_faible"},
            "right": {"prediction": "risque_modere"},
        },
    }
    client = {"income": 4200.0, "debt_ratio": 0.28}
    print("\n=== Inférence récursive sur arbre de décision ===")
    print(f"Client {client} -> prédiction : {predict_tree(decision_tree, client)}")

    # 3. Coût de la récursion naïve vs itération
    calls = [0]
    n = 20
    res_rec = fib_naive(n, calls)
    res_iter = fib_iterative(n)
    print(f"\n=== Fibonacci(n={n}) ===")
    print(f"Récursif naïf : résultat={res_rec}, nombre d'appels={calls[0]}")
    print(f"Itératif      : résultat={res_iter}, itérations={n - 1}")
