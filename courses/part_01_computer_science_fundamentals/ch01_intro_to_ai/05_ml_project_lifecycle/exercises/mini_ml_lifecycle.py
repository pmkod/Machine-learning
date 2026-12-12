"""Mini cycle de vie ML de bout en bout : split, baseline, modèle, évaluation et suivi de drift."""

# Jeu de données synthétique : (surface_m2, prix_k_euros)
DATASET: list[tuple[float, float]] = [
    (20.0, 95.0),
    (25.0, 118.0),
    (30.0, 140.0),
    (35.0, 158.0),
    (40.0, 182.0),
    (45.0, 205.0),
    (50.0, 224.0),
    (55.0, 248.0),
    (60.0, 270.0),
    (65.0, 290.0),
    (70.0, 315.0),
    (75.0, 336.0),
]


def mae(y_true: list[float], y_pred: list[float]) -> float:
    """Erreur absolue moyenne (Mean Absolute Error)."""
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)


def fit_linear_regression(train: list[tuple[float, float]]) -> tuple[float, float]:
    """Ajuste y = a * x + b par moindres carrés ordinaires sur le jeu d'entraînement uniquement."""
    xs = [x for x, _ in train]
    ys = [y for _, y in train]
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)

    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = sum((x - mean_x) ** 2 for x in xs)
    slope = numerator / denominator
    intercept = mean_y - slope * mean_x
    return slope, intercept


def detect_input_drift(train_xs: list[float], prod_xs: list[float], max_rel_shift: float = 0.25) -> bool:
    """Détecte une dérive simple de la moyenne des entrées en production."""
    train_mean = sum(train_xs) / len(train_xs)
    prod_mean = sum(prod_xs) / len(prod_xs)
    rel_shift = abs(prod_mean - train_mean) / train_mean
    return rel_shift > max_rel_shift


if __name__ == "__main__":
    # 1. Séparation train / validation / test (sans fuite de données)
    train_set = [DATASET[i] for i in (0, 2, 3, 5, 6, 8, 9, 11)]
    val_set = [DATASET[i] for i in (1, 7)]
    test_set = [DATASET[i] for i in (4, 10)]

    # 2. Baseline simple : prédire toujours la moyenne du train
    train_mean_price = sum(y for _, y in train_set) / len(train_set)
    val_targets = [y for _, y in val_set]
    baseline_val_mae = mae(val_targets, [train_mean_price] * len(val_set))

    # 3. Modèle linéaire entraîné uniquement sur train
    slope, intercept = fit_linear_regression(train_set)
    linear_val_preds = [slope * x + intercept for x, _ in val_set]
    linear_val_mae = mae(val_targets, linear_val_preds)

    # 4. Évaluation finale sur le jeu de test (une seule fois, après sélection)
    test_targets = [y for _, y in test_set]
    linear_test_preds = [slope * x + intercept for x, _ in test_set]
    linear_test_mae = mae(test_targets, linear_test_preds)

    # 5. Monitoring en production : détection d'un changement de distribution des surfaces
    train_surfaces = [x for x, _ in train_set]
    prod_surfaces = [110.0, 125.0, 140.0]  # Maisons bien plus grandes qu'à l'entraînement
    drift_alert = detect_input_drift(train_surfaces, prod_surfaces)

    print(f"Baseline (moyenne) - MAE validation : {baseline_val_mae:.2f} k€")
    print(f"Modèle linéaire    - MAE validation : {linear_val_mae:.2f} k€ (prix = {slope:.2f}*surface + {intercept:.2f})")
    print(f"Modèle sélectionné - MAE test       : {linear_test_mae:.2f} k€")
    print(f"Alerte de data drift en production  : {drift_alert}")
