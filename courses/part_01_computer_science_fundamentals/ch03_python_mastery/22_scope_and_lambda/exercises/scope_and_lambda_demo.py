"""Démonstration de la règle LEGB, des fermetures (closures) et de lambda."""

# Portée globale (Global)
DEFAULT_THRESHOLD = 0.5


def make_threshold_classifier(threshold: float = DEFAULT_THRESHOLD):
    """Retourne une fonction de classification configurée par fermeture (Enclosing)."""
    call_count = 0  # Variable dans la portée englobante (Enclosing)

    def classify(probability: float) -> int:
        nonlocal call_count  # Permet de réassigner call_count dans la portée englobante
        call_count += 1
        label = 1 if probability >= threshold else 0  # Portée locale (Local)
        return label

    def get_call_count() -> int:
        return call_count

    return classify, get_call_count


if __name__ == "__main__":
    # 1. Règle LEGB + fermeture (closure)
    predict_strict, count_calls = make_threshold_classifier(threshold=0.7)
    probas = [0.25, 0.72, 0.68, 0.91]
    preds = [predict_strict(p) for p in probas]
    print(f"Probabilités : {probas}")
    print(f"Prédictions (seuil 0.7) : {preds}")
    print(f"Nombre d'appels enregistrés : {count_calls()}")

    # 2. Fonctions lambda : idéales comme clé de tri ponctuelle
    experiments = [
        {"name": "logreg_v1", "f1": 0.81, "latency_ms": 2.4},
        {"name": "rf_v2", "f1": 0.89, "latency_ms": 18.5},
        {"name": "gbdt_v1", "f1": 0.89, "latency_ms": 9.1},
    ]

    # Trier par score F1 décroissant, puis par latence croissante en cas d'égalité
    ranked = sorted(
        experiments,
        key=lambda exp: (-exp["f1"], exp["latency_ms"]),
    )
    print("\nClassement des modèles (meilleur F1, puis latence la plus faible) :")
    for rank, exp in enumerate(ranked, start=1):
        print(f"  {rank}. {exp['name']} -> F1={exp['f1']:.2f}, latence={exp['latency_ms']} ms")
