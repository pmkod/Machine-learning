"""Exemple de code Python conforme à PEP 8, documenté et typé.

Illustre les bonnes pratiques (point 3.37) appliquées au calcul
de métriques de classification binaire en Machine Learning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

DEFAULT_THRESHOLD: float = 0.5


@dataclass(frozen=True)
class BinaryMetrics:
    """Regroupe les métriques principales d'un classifieur binaire.

    Attributes:
        accuracy: Proportion totale de prédictions correctes.
        precision: Proportion de vrais positifs parmi les positifs prédits.
        recall: Proportion de vrais positifs détectés parmi les positifs réels.
    """

    accuracy: float
    precision: float
    recall: float


def binarize_probabilities(
    probabilities: Sequence[float],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[int]:
    """Convertit des probabilités en prédictions binaires (0 ou 1).

    Args:
        probabilities: Probabilités prédites comprises dans [0.0, 1.0].
        threshold: Seuil de décision au-delà duquel la classe 1 est prédite.

    Returns:
        Liste d'entiers binaires (0 ou 1) de même longueur que l'entrée.

    Raises:
        ValueError: Si le seuil est hors de [0.0, 1.0] ou si une probabilité
            est invalide.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Seuil invalide : {threshold} (attendu dans [0.0, 1.0]).")

    predictions: list[int] = []
    for prob in probabilities:
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"Probabilité invalide : {prob}.")
        predictions.append(1 if prob >= threshold else 0)
    return predictions


def compute_binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> BinaryMetrics:
    """Calcule accuracy, précision et rappel pour une classification binaire.

    Args:
        y_true: Étiquettes réelles (0 ou 1).
        y_pred: Étiquettes prédites (0 ou 1).

    Returns:
        Un objet BinaryMetrics contenant les scores arrondis à 4 décimales.

    Raises:
        ValueError: Si les séquences sont vides ou de longueurs différentes.
    """
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true et y_pred doivent être non vides et de même taille.")

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    total = len(y_true)
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return BinaryMetrics(
        accuracy=round(accuracy, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
    )


if __name__ == "__main__":
    y_true_sample = [1, 0, 1, 1, 0, 1, 0, 0]
    y_probs_sample = [0.92, 0.15, 0.61, 0.40, 0.72, 0.85, 0.10, 0.30]

    y_pred_sample = binarize_probabilities(y_probs_sample, threshold=0.5)
    metrics = compute_binary_metrics(y_true_sample, y_pred_sample)

    print("Prédictions binaires :", y_pred_sample)
    print(f"Accuracy  : {metrics.accuracy:.2%}")
    print(f"Précision : {metrics.precision:.2%}")
    print(f"Rappel    : {metrics.recall:.2%}")
    print("Annotations de compute_binary_metrics :", compute_binary_metrics.__annotations__)
