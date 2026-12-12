"""Démonstration des algorithmes de recherche (linéaire, binaire, bisect, BFS).

Exemples orientés ingénierie ML : recherche dans des scores triés,
recherche d'un premier seuil valide et parcours en largeur d'un graphe de pipeline.
"""

from bisect import bisect_left
from collections import deque


def linear_search(values: list[float], target: float) -> tuple[int, int]:
    """Recherche linéaire : retourne (index, nb_comparaisons). Retourne -1 si absent."""
    comparisons = 0
    for index, value in enumerate(values):
        comparisons += 1
        if value == target:
            return index, comparisons
    return -1, comparisons


def binary_search(sorted_values: list[float], target: float) -> tuple[int, int]:
    """Recherche binaire sur une liste triée : retourne (index, nb_comparaisons)."""
    left = 0
    right = len(sorted_values) - 1
    comparisons = 0

    while left <= right:
        mid = left + (right - left) // 2
        comparisons += 1
        if sorted_values[mid] == target:
            return mid, comparisons
        if sorted_values[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1, comparisons


def first_threshold_reaching_precision(
    thresholds: list[float],
    precisions: list[float],
    min_precision: float,
) -> float | None:
    """Trouve le plus petit seuil dont la précision >= min_precision (liste monotone).

    Suppose que `precisions` est triée par ordre croissant avec `thresholds`.
    """
    idx = bisect_left(precisions, min_precision)
    if idx == len(thresholds):
        return None
    return thresholds[idx]


def bfs_shortest_path(
    graph: dict[str, list[str]], start: str, goal: str
) -> list[str] | None:
    """Trouve le plus court chemin (en nombre d'arêtes) entre start et goal via BFS."""
    if start == goal:
        return [start]

    queue: deque[list[str]] = deque([[start]])
    visited: set[str] = {start}

    while queue:
        path = queue.popleft()
        node = path[-1]
        for neighbor in graph.get(node, []):
            if neighbor == goal:
                return path + [neighbor]
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(path + [neighbor])

    return None


if __name__ == "__main__":
    # 1. Comparaison recherche linéaire vs recherche binaire sur 10 000 identifiants triés
    dataset_ids = [float(i) for i in range(10_000)]
    target_id = 8_742.0

    lin_idx, lin_cmp = linear_search(dataset_ids, target_id)
    bin_idx, bin_cmp = binary_search(dataset_ids, target_id)

    print("=== Recherche linéaire vs binaire (n = 10 000) ===")
    print(f"Linéaire : index={lin_idx}, comparaisons={lin_cmp}")
    print(f"Binaire  : index={bin_idx}, comparaisons={bin_cmp}")

    # 2. Recherche du premier seuil de classification atteignant 90 % de précision
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    precisions = [0.55, 0.62, 0.71, 0.78, 0.84, 0.89, 0.92, 0.95, 0.98]
    chosen = first_threshold_reaching_precision(thresholds, precisions, min_precision=0.90)
    print("\n=== Recherche de seuil avec bisect_left ===")
    print(f"Premier seuil avec précision >= 0.90 : {chosen}")

    # 3. Parcours en largeur (BFS) sur un graphe de tâches d'un pipeline ML
    pipeline_graph = {
        "raw_data": ["clean_data", "eda_report"],
        "clean_data": ["features", "data_validation"],
        "features": ["train_model"],
        "data_validation": ["train_model"],
        "train_model": ["evaluate", "export_onnx"],
        "evaluate": ["deploy"],
        "export_onnx": ["deploy"],
    }
    shortest = bfs_shortest_path(pipeline_graph, "raw_data", "deploy")
    print("\n=== Plus court chemin BFS dans un graphe de pipeline ===")
    print(" -> ".join(shortest) if shortest else "Aucun chemin trouvé")
