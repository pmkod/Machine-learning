"""Compromis temps / mémoire sur la détection de doublons.

Compare deux algorithmes résolvant le même problème :
1. Double boucle : peu de mémoire additionnelle O(1), mais temps quadratique O(n^2).
2. Ensemble (set) : mémoire linéaire O(n), mais temps linéaire O(n).
"""

import time
import tracemalloc
from typing import Callable, Sequence


def has_duplicate_nested_loops(items: Sequence[int]) -> bool:
    """Détecte un doublon sans structure auxiliaire : temps O(n^2), espace O(1)."""
    n = len(items)
    for i in range(n):
        for j in range(i + 1, n):
            if items[i] == items[j]:
                return True
    return False


def has_duplicate_with_set(items: Sequence[int]) -> bool:
    """Détecte un doublon avec un ensemble : temps O(n), espace O(n)."""
    seen: set[int] = set()
    for item in items:
        if item in seen:
            return True
        seen.add(item)
    return False


def benchmark(func: Callable[[Sequence[int]], bool], data: Sequence[int]) -> tuple[bool, float, int]:
    """Mesure le résultat, le temps d'exécution (ms) et le pic mémoire (Ko)."""
    tracemalloc.start()
    start = time.perf_counter()
    result = func(data)
    elapsed_ms = (time.perf_counter() - start) * 1000
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, elapsed_ms, peak_bytes // 1024


if __name__ == "__main__":
    # Pire cas : aucun doublon, l'algorithme doit inspecter toutes les données.
    for size in (500, 2_000, 4_000):
        dataset = list(range(size))
        res_loop, t_loop, mem_loop = benchmark(has_duplicate_nested_loops, dataset)
        res_set, t_set, mem_set = benchmark(has_duplicate_with_set, dataset)
        assert res_loop == res_set is False
        print(
            f"n={size:4d} | "
            f"Double boucle : {t_loop:7.2f} ms, pic mémoire={mem_loop:3d} Ko | "
            f"Set : {t_set:6.3f} ms, pic mémoire={mem_set:3d} Ko"
        )
