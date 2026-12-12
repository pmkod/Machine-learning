"""Démonstration des algorithmes de tri, de la stabilité et du Top-k en Python.

Compare tri par insertion (O(n^2)), tri fusion (O(n log n), stable),
tri natif Timsort (sorted) et extraction Top-k via heapq.nlargest.
"""

import heapq
from dataclasses import dataclass


def insertion_sort(values: list[int]) -> list[int]:
    """Tri par insertion (stable, O(n^2) au pire, O(n) si déjà trié)."""
    arr = values.copy()
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    return arr


def merge_sort(values: list[int]) -> list[int]:
    """Tri fusion (diviser pour régner, stable, O(n log n) garanti)."""
    if len(values) <= 1:
        return values.copy()

    mid = len(values) // 2
    left = merge_sort(values[:mid])
    right = merge_sort(values[mid:])
    return _merge(left, right)


def _merge(left: list[int], right: list[int]) -> list[int]:
    """Fusionne deux listes déjà triées en préservant la stabilité (<=)."""
    merged: list[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


@dataclass(frozen=True)
class ModelRun:
    name: str
    f1_score: float
    train_seconds: float


if __name__ == "__main__":
    sample = [42, 7, 19, 3, 19, 88, 12, 1]
    print("=== Comparaison des implémentations ===")
    print(f"Entrée         : {sample}")
    print(f"Insertion sort : {insertion_sort(sample)}")
    print(f"Merge sort     : {merge_sort(sample)}")
    print(f"Timsort native : {sorted(sample)}")

    # Démonstration de la stabilité de Timsort pour un tri multi-critères :
    # Objectif : meilleur F1 décroissant, puis en cas d'égalité, temps d'entraînement croissant.
    runs = [
        ModelRun("rf_v1", f1_score=0.88, train_seconds=12.4),
        ModelRun("xgb_v1", f1_score=0.91, train_seconds=25.0),
        ModelRun("logreg_v1", f1_score=0.88, train_seconds=1.8),
        ModelRun("mlp_v1", f1_score=0.91, train_seconds=41.2),
        ModelRun("lgbm_v1", f1_score=0.91, train_seconds=9.5),
    ]

    # Étape 1 : trier par critère secondaire (temps croissant)
    by_time = sorted(runs, key=lambda r: r.train_seconds)
    # Étape 2 : trier par critère principal (F1 décroissant) — la stabilité préserve l'ordre du temps !
    ranked = sorted(by_time, key=lambda r: r.f1_score, reverse=True)

    print("\n=== Tri multi-critères grâce à la stabilité (F1 desc, puis temps asc) ===")
    for run in ranked:
        print(f"{run.name:10s} | F1={run.f1_score:.2f} | temps={run.train_seconds:4.1f}s")

    # Extraction Top-k efficace en O(n log k) sans trier toute la liste
    top_2 = heapq.nlargest(2, runs, key=lambda r: (r.f1_score, -r.train_seconds))
    print("\n=== Top-2 via heapq.nlargest (O(n log k)) ===")
    for run in top_2:
        print(f"{run.name:10s} | F1={run.f1_score:.2f} | temps={run.train_seconds:4.1f}s")
