"""Fonctions de prétraitement ML et tests unitaires (point 3.38).

Ce fichier peut être exécuté directement avec `python3` (bibliothèque standard)
ou découvert automatiquement par `pytest` grâce aux fonctions `test_*`.
"""

from __future__ import annotations

from typing import Sequence


def min_max_scale(values: Sequence[float]) -> list[float]:
    """Normalise une séquence numérique dans l'intervalle [0.0, 1.0].

    Si toutes les valeurs sont identiques, renvoie une liste de 0.0
    pour éviter une division par zéro.
    """
    if not values:
        raise ValueError("La séquence ne doit pas être vide.")

    min_val = min(values)
    max_val = max(values)
    span = max_val - min_val

    if span == 0.0:
        return [0.0 for _ in values]

    return [(x - min_val) / span for x in values]


def clip_values(
    values: Sequence[float],
    low: float,
    high: float,
) -> list[float]:
    """Borne chaque valeur dans l'intervalle fermé [low, high]."""
    if low > high:
        raise ValueError(f"Borne invalide : low ({low}) > high ({high}).")
    return [min(max(x, low), high) for x in values]


# --- Tests unitaires (style compatible pytest et exécution directe) ---


def test_min_max_scale_standard() -> None:
    """Vérifie le cas nominal de normalisation."""
    result = min_max_scale([10.0, 20.0, 30.0])
    expected = [0.0, 0.5, 1.0]
    assert len(result) == len(expected)
    for got, exp in zip(result, expected):
        assert abs(got - exp) < 1e-9, f"Attendu {exp}, obtenu {got}"


def test_min_max_scale_constant_values() -> None:
    """Cas limite : toutes les valeurs sont identiques (pas de ZeroDivisionError)."""
    assert min_max_scale([5.0, 5.0, 5.0]) == [0.0, 0.0, 0.0]


def test_min_max_scale_empty_raises() -> None:
    """Cas d'erreur : une liste vide doit lever ValueError."""
    try:
        min_max_scale([])
    except ValueError:
        return
    raise AssertionError("ValueError attendue pour une séquence vide.")


def test_clip_values_bounds() -> None:
    """Vérifie l'écrêtage des valeurs extrêmes."""
    assert clip_values([-5.0, 0.0, 2.5, 10.0], low=0.0, high=5.0) == [
        0.0,
        0.0,
        2.5,
        5.0,
    ]


def test_clip_values_invalid_bounds() -> None:
    """Cas d'erreur : low > high doit lever ValueError."""
    try:
        clip_values([1.0, 2.0], low=5.0, high=1.0)
    except ValueError:
        return
    raise AssertionError("ValueError attendue lorsque low > high.")


def run_all_tests() -> None:
    """Exécute manuellement tous les tests `test_*` du module."""
    tests = [
        test_min_max_scale_standard,
        test_min_max_scale_constant_values,
        test_min_max_scale_empty_raises,
        test_clip_values_bounds,
        test_clip_values_invalid_bounds,
    ]
    for test_fn in tests:
        test_fn()
        print(f"[PASS] {test_fn.__name__}")
    print(f"\nSuccès : {len(tests)}/{len(tests)} tests passés.")


if __name__ == "__main__":
    run_all_tests()
