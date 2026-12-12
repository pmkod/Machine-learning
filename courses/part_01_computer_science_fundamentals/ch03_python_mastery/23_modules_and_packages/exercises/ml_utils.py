"""Module utilitaire de prétraitement et d'évaluation (réutilisable par import)."""


def min_max_scale(values: list[float]) -> list[float]:
    """Normalise une liste de nombres dans l'intervalle [0.0, 1.0]."""
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high == low:
        return [0.0 for _ in values]
    return [(v - low) / (high - low) for v in values]


def mean_absolute_error(y_true: list[float], y_pred: list[float]) -> float:
    """Calcule l'erreur absolue moyenne (MAE)."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Les listes doivent être non vides et de même taille.")
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)


# Ce bloc ne s'exécute QUE si ce fichier est lancé directement, pas lors d'un import
if __name__ == "__main__":
    print(f"[ml_utils] Exécution directe (__name__ == {__name__!r})")
    sample = [10.0, 20.0, 30.0]
    print("Normalisation test :", min_max_scale(sample))
