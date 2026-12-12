"""Démonstration des dictionnaires Python : accès sûr, parcours et comptage."""


def count_labels(labels: list[str]) -> dict[str, int]:
    """Compte la fréquence de chaque classe dans un jeu de données."""
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts


def main() -> None:
    # 1. Configuration d'un entraînement ML sous forme de dictionnaire
    model_config = {
        "model": "gradient_boosting",
        "learning_rate": 0.05,
        "max_depth": 6,
    }

    # Accès sûr avec .get() (évite KeyError si la clé est absente)
    lr = model_config.get("learning_rate")
    seed = model_config.get("random_seed", 42)
    print(f"learning_rate={lr}, random_seed (défaut)={seed}")

    # 2. Fusion de configurations avec l'opérateur | (Python 3.9+)
    overrides = {"learning_rate": 0.01, "random_seed": 123}
    effective_config = model_config | overrides
    print("Configuration fusionnée :", effective_config)

    # 3. Parcours des paires clé/valeur avec .items()
    print("Paramètres actifs :")
    for key, value in effective_config.items():
        print(f"  - {key}: {value}")

    # 4. Cas d'usage classique : distribution des classes d'un dataset
    dataset_labels = ["spam", "ham", "ham", "spam", "ham", "ham", "phishing"]
    distribution = count_labels(dataset_labels)
    print("Distribution des classes :", distribution)


if __name__ == "__main__":
    main()
