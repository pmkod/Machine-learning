"""Comparaison des ordres de grandeur de la notation Big O.

Affiche le nombre théorique d'opérations pour différentes classes de complexité
et mesure des opérations concrètes en Python pour illustrer leur croissance.
"""

import math
from typing import Sequence


def constant_op(data: Sequence[int]) -> int:
    """O(1) : accès direct au dernier élément."""
    return data[-1]


def logarithmic_steps(n: int) -> int:
    """O(log n) : nombre de divisions par 2 avant d'atteindre 1."""
    steps = 0
    value = n
    while value > 1:
        value //= 2
        steps += 1
    return steps


def linear_sum(data: Sequence[int]) -> tuple[int, int]:
    """O(n) : parcourt chaque élément une fois et compte les opérations."""
    total = 0
    steps = 0
    for x in data:
        total += x
        steps += 1
    return total, steps


def quadratic_pairs(data: Sequence[int]) -> int:
    """O(n^2) : compte le nombre de paires (i, j) avec i < j."""
    steps = 0
    n = len(data)
    for i in range(n):
        for j in range(i + 1, n):
            steps += 1
    return steps


if __name__ == "__main__":
    print("=== Croissance théorique (nombre d'opérations approximatif) ===")
    print(f"{'n':>8} | {'O(1)':>6} | {'O(log n)':>10} | {'O(n)':>8} | {'O(n log n)':>12} | {'O(n^2)':>12}")
    print("-" * 70)
    for n in (10, 100, 1_000, 10_000):
        log_n = math.log2(n)
        n_log_n = int(n * log_n)
        n_sq = n * n
        print(f"{n:8d} | {1:6d} | {log_n:10.1f} | {n:8d} | {n_log_n:12d} | {n_sq:12d}")

    print("\n=== Comptage réel sur des fonctions Python (n = 1000) ===")
    sample = list(range(1_000))
    _ = constant_op(sample)
    log_s = logarithmic_steps(len(sample))
    _, lin_s = linear_sum(sample)
    quad_s = quadratic_pairs(sample)
    print(f"O(1)     -> 1 accès direct")
    print(f"O(log n) -> {log_s} divisions")
    print(f"O(n)     -> {lin_s} additions")
    print(f"O(n^2)   -> {quad_s} comparaisons de paires (n*(n-1)/2)")
