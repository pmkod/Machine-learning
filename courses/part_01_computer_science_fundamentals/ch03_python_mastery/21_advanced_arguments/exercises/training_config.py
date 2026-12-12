"""Démonstration des arguments avancés : valeurs par défaut, nommés, *args, **kwargs."""


def build_experiment_config(
    model_name: str,
    learning_rate: float = 0.01,
    epochs: int = 10,
    tags: list[str] | None = None,
    **hyperparams: float | int | str | bool,
) -> dict[str, object]:
    """Construit un dictionnaire de configuration reproductible pour un entraînement."""
    # Bon réflexe : créer une nouvelle liste si tags vaut None (jamais tags=[])
    safe_tags = list(tags) if tags is not None else []

    config: dict[str, object] = {
        "model": model_name,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "tags": safe_tags,
    }
    config.update(hyperparams)
    return config


def mean_loss(*losses: float) -> float:
    """Calcule la moyenne d'un nombre variable de valeurs de perte."""
    if not losses:
        raise ValueError("Au moins une valeur de perte est requise.")
    return sum(losses) / len(losses)


if __name__ == "__main__":
    # 1. Arguments positionnels + valeurs par défaut
    cfg_baseline = build_experiment_config("logistic_regression")
    print("Baseline :", cfg_baseline)

    # 2. Arguments nommés + **kwargs pour des hyperparamètres spécifiques
    cfg_rf = build_experiment_config(
        model_name="random_forest",
        epochs=1,
        tags=["tabular", "v1"],
        n_estimators=200,
        max_depth=12,
    )
    print("Random Forest :", cfg_rf)

    # 3. *args pour agréger un nombre arbitraire de pertes
    avg = mean_loss(0.82, 0.64, 0.51, 0.45)
    print(f"Perte moyenne (4 époques) : {avg:.4f}")

    # 4. Déballage (unpacking) d'une liste avec * et d'un dict avec **
    batch_losses = [0.40, 0.35, 0.30]
    extra_params = {"dropout": 0.2, "batch_size": 64}
    print(f"Perte moyenne (liste déballée) : {mean_loss(*batch_losses):.4f}")
    cfg_mlp = build_experiment_config("mlp", learning_rate=0.001, **extra_params)
    print("MLP :", cfg_mlp)
