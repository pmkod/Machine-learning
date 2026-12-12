"""Comparaison entre une règle écrite à la main et un seuil appris sur des données."""

from typing import Iterable


# Données d'entraînement : (nombre_de_mots_suspects, est_spam)
TRAIN_EMAILS: list[tuple[int, int]] = [
    (0, 0),
    (1, 0),
    (1, 0),
    (2, 0),
    (2, 0),
    (3, 1),
    (4, 1),
    (5, 1),
    (6, 1),
    (7, 1),
]

# Données de test (jamais vues pendant l'apprentissage)
TEST_EMAILS: list[tuple[int, int]] = [
    (0, 0),
    (2, 0),
    (3, 1),
    (4, 1),
    (5, 1),
]


def predict_with_threshold(suspicious_words: int, threshold: int) -> int:
    """Prédit 1 (spam) si le nombre de mots suspects >= seuil, sinon 0."""
    return 1 if suspicious_words >= threshold else 0


def accuracy(dataset: Iterable[tuple[int, int]], threshold: int) -> float:
    """Calcule la proportion de prédictions correctes."""
    items = list(dataset)
    correct = sum(
        1 for count, label in items if predict_with_threshold(count, threshold) == label
    )
    return correct / len(items)


def learn_best_threshold(train_data: list[tuple[int, int]]) -> int:
    """Apprend le seuil qui maximise l'exactitude sur les données d'entraînement."""
    candidate_thresholds = range(0, max(count for count, _ in train_data) + 2)
    return max(candidate_thresholds, key=lambda t: accuracy(train_data, t))


if __name__ == "__main__":
    manual_threshold = 5  # Règle arbitraire choisie par un humain
    learned_threshold = learn_best_threshold(TRAIN_EMAILS)

    print(f"Seuil manuel : {manual_threshold}")
    print(f"  Exactitude (train) : {accuracy(TRAIN_EMAILS, manual_threshold):.0%}")
    print(f"  Exactitude (test)  : {accuracy(TEST_EMAILS, manual_threshold):.0%}")

    print(f"Seuil appris : {learned_threshold}")
    print(f"  Exactitude (train) : {accuracy(TRAIN_EMAILS, learned_threshold):.0%}")
    print(f"  Exactitude (test)  : {accuracy(TEST_EMAILS, learned_threshold):.0%}")
