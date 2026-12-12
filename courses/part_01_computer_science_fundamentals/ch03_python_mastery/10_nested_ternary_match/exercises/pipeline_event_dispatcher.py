"""Clauses de garde, opérateur ternaire et match/case (Python 3.10+)."""


def evaluate_training_eligibility(
    num_samples: int,
    has_labels: bool,
    gpu_available: bool,
) -> str:
    """Vérifie si un entraînement peut démarrer avec des clauses de garde (sans imbrication)."""
    if num_samples < 100:
        return "BLOQUE : jeu de données insuffisant (< 100 lignes)."
    if not has_labels:
        return "BLOQUE : étiquettes manquantes pour l'apprentissage supervisé."

    # Opérateur ternaire : concis pour choisir entre deux valeurs simples
    device = "GPU" if gpu_available else "CPU"
    return f"PRET : entraînement lancé sur {device} ({num_samples} exemples)."


def handle_pipeline_event(event: dict[str, object]) -> str:
    """Route un événement structuré du pipeline ML avec match/case."""
    match event:
        case {"type": "train", "epochs": int(epochs)} if epochs > 0:
            return f"Lancement de l'entraînement pour {epochs} époques."
        case {"type": "train", "epochs": epochs}:
            return f"Configuration invalide : epochs={epochs!r} doit être un entier > 0."
        case {"type": "evaluate", "metric": "f1" | "roc_auc" as metric}:
            return f"Évaluation lancée avec la métrique prioritaire '{metric}'."
        case {"type": "deploy", "env": env, "threshold": float(th)} if 0.0 <= th <= 1.0:
            return f"Déploiement vers '{env}' avec seuil de décision {th:.2f}."
        case _:
            return f"Événement non reconnu ou incomplet : {event}"


if __name__ == "__main__":
    print("=== Clauses de garde & opérateur ternaire ===")
    print(evaluate_training_eligibility(50, True, True))
    print(evaluate_training_eligibility(500, False, True))
    print(evaluate_training_eligibility(1200, True, False))
    print(evaluate_training_eligibility(1200, True, True))

    print("\n=== Filtrage par motif (match / case) ===")
    events: list[dict[str, object]] = [
        {"type": "train", "epochs": 10},
        {"type": "train", "epochs": -3},
        {"type": "evaluate", "metric": "roc_auc"},
        {"type": "deploy", "env": "staging", "threshold": 0.75},
        {"type": "unknown"},
    ]
    for ev in events:
        print(f"{ev} -> {handle_pipeline_event(ev)}")
