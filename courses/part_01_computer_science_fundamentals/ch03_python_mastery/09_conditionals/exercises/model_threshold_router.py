"""Routage de décisions d'un classifieur à l'aide de if / elif / else."""


def classify_prediction(score: float, is_valid: bool = True) -> str:
    """Attribue une décision métier à partir d'un score de confiance [0.0, 1.0]."""
    if not is_valid:
        return "REJETE_DONNEE_INVALIDE"
    elif score < 0.0 or score > 1.0:
        return "ERREUR_SCORE_HORS_BORNES"
    elif score >= 0.85:
        return "AUTO_ACCEPTE"
    elif score >= 0.50:
        return "REVUE_HUMAINE"
    else:
        return "AUTO_REJETE"


if __name__ == "__main__":
    samples = [
        (0.92, True),
        (0.67, True),
        (0.21, True),
        (1.15, True),
        (0.95, False),
    ]

    for score, is_valid in samples:
        decision = classify_prediction(score, is_valid)
        print(f"score={score:4.2f}, valide={str(is_valid):5s} -> {decision}")
