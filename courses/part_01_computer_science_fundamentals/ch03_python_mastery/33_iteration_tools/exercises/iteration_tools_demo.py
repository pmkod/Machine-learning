"""Démonstration des outils d'itération essentiels en Python.

Illustre enumerate, zip (avec strict=True), sorted, any, all, map et filter
sur un mini-scénario d'évaluation de prédictions en Machine Learning.
"""


def evaluate_predictions(y_true: list[int], y_pred: list[int]) -> None:
    """Analyse des prédictions binaires à l'aide des outils d'itération natifs."""
    # 1. Validation des entrées avec all() et any()
    valid_labels = all(label in (0, 1) for label in y_true)
    has_positive = any(label == 1 for label in y_true)
    print(f"Étiquettes valides (0 ou 1) : {valid_labels}")
    print(f"Au moins un exemple positif : {has_positive}")

    # 2. Parcours parallèle sécurisé avec zip(..., strict=True) et enumerate()
    errors: list[tuple[int, int, int]] = []
    for idx, (true_val, pred_val) in enumerate(
        zip(y_true, y_pred, strict=True), start=1
    ):
        if true_val != pred_val:
            errors.append((idx, true_val, pred_val))

    accuracy = (len(y_true) - len(errors)) / len(y_true)
    print(f"Exactitude (accuracy) : {accuracy:.2%}")
    print(f"Erreurs détectées (index 1-based, vrai, prédit) : {errors}")


def rank_models(experiments: list[dict[str, float | str]]) -> list[dict[str, float | str]]:
    """Trie des expériences par score F1 décroissant, puis par latence croissante."""
    return sorted(
        experiments,
        key=lambda exp: (-float(exp["f1"]), float(exp["latency_ms"])),
    )


if __name__ == "__main__":
    y_true_sample = [1, 0, 1, 1, 0, 0]
    y_pred_sample = [1, 0, 0, 1, 1, 0]
    evaluate_predictions(y_true_sample, y_pred_sample)

    print()
    runs: list[dict[str, float | str]] = [
        {"name": "logreg_v1", "f1": 0.84, "latency_ms": 4.2},
        {"name": "rf_v1", "f1": 0.89, "latency_ms": 18.5},
        {"name": "gbdt_v1", "f1": 0.89, "latency_ms": 9.1},
        {"name": "mlp_v1", "f1": 0.87, "latency_ms": 12.0},
    ]
    ranked = rank_models(runs)
    print("Classement des modèles (F1 desc, latence asc) :")
    for rank, run in enumerate(ranked, start=1):
        print(f"  {rank}. {run['name']} (F1={run['f1']:.2f}, latence={run['latency_ms']} ms)")

    # 3. Aperçu de map() et filter() (itérateurs paresseux)
    raw_scores = ["0.91", "0.42", "0.78", "0.15"]
    parsed_scores = map(float, raw_scores)
    high_scores = list(filter(lambda s: s >= 0.5, parsed_scores))
    print(f"\nScores >= 0.5 (via map + filter) : {high_scores}")
