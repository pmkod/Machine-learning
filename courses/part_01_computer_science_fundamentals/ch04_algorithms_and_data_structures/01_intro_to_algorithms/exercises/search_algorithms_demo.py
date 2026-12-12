"""Démonstration d'algorithmes de recherche : linéaire vs dichotomique.

Compare le nombre d'étapes nécessaires pour trouver une cible dans une liste triée,
afin d'illustrer les propriétés d'un algorithme (préconditions, terminaison, efficacité).
"""

from typing import Sequence


def linear_search(values: Sequence[int], target: int) -> tuple[int, int]:
    """Recherche séquentielle : renvoie (indice_ou_-1, nombre_de_comparaisons)."""
    comparisons = 0
    for index, value in enumerate(values):
        comparisons += 1
        if value == target:
            return index, comparisons
    return -1, comparisons


def binary_search(sorted_values: Sequence[int], target: int) -> tuple[int, int]:
    """Recherche dichotomique sur une séquence triée : renvoie (indice_ou_-1, comparaisons)."""
    low = 0
    high = len(sorted_values) - 1
    comparisons = 0

    while low <= high:
        mid = (low + high) // 2
        comparisons += 1
        guess = sorted_values[mid]

        if guess == target:
            return mid, comparisons
        if guess < target:
            low = mid + 1
        else:
            high = mid - 1

    return -1, comparisons


if __name__ == "__main__":
    sorted_ids = list(range(0, 100_000, 2))  # 50 000 identifiants pairs triés
    targets = [42, 99_998, 50_001]  # début, fin, absent

    print(f"Taille du jeu de données trié : {len(sorted_ids)} éléments\n")
    for target in targets:
        lin_idx, lin_steps = linear_search(sorted_ids, target)
        bin_idx, bin_steps = binary_search(sorted_ids, target)
        print(
            f"Cible {target:6d} | "
            f"Linéaire : idx={lin_idx:5d} ({lin_steps:5d} étapes) | "
            f"Dichotomique : idx={bin_idx:5d} ({bin_steps:2d} étapes)"
        )
