"""Illustration minimale des 3 grands paradigmes du Machine Learning (stdlib uniquement)."""


def supervised_1nn(train_data: list[tuple[float, str]], query: float) -> str:
    """Apprentissage supervisé : prédit l'étiquette du point d'entraînement le plus proche."""
    nearest_x, nearest_label = min(train_data, key=lambda item: abs(item[0] - query))
    return nearest_label


def unsupervised_kmeans_1d(values: list[float], iterations: int = 5) -> dict[str, list[float]]:
    """Apprentissage non supervisé : regroupe des valeurs non étiquetées en 2 clusters."""
    c1, c2 = min(values), max(values)
    cluster_1: list[float] = []
    cluster_2: list[float] = []

    for _ in range(iterations):
        cluster_1 = [v for v in values if abs(v - c1) <= abs(v - c2)]
        cluster_2 = [v for v in values if abs(v - c1) > abs(v - c2)]
        if cluster_1:
            c1 = sum(cluster_1) / len(cluster_1)
        if cluster_2:
            c2 = sum(cluster_2) / len(cluster_2)

    return {"cluster_bas": cluster_1, "cluster_haut": cluster_2}


def reinforcement_value_update(rewards_by_action: dict[str, list[float]]) -> str:
    """Apprentissage par renforcement (bandit simplifié) : choisit l'action de récompense moyenne maximale."""
    estimated_values = {
        action: sum(rewards) / len(rewards)
        for action, rewards in rewards_by_action.items()
    }
    return max(estimated_values, key=estimated_values.get)  # type: ignore[arg-type]


if __name__ == "__main__":
    # 1. Supervisé : (taille_tumeur_mm, diagnostic)
    labeled_samples = [(1.2, "bénin"), (1.8, "bénin"), (4.5, "malin"), (5.1, "malin")]
    new_case = 4.2
    print(f"[Supervisé] Cas {new_case} mm -> prédiction : {supervised_1nn(labeled_samples, new_case)}")

    # 2. Non supervisé : paniers moyens (€) sans étiquettes
    unlabeled_baskets = [12.0, 15.5, 18.0, 82.0, 89.5, 95.0]
    clusters = unsupervised_kmeans_1d(unlabeled_baskets)
    print(f"[Non supervisé] Clusters découverts : {clusters}")

    # 3. Renforcement : récompenses observées après plusieurs essais par action
    observed_rewards = {
        "stratégie_A": [0.0, 1.0, 0.0, 0.0],
        "stratégie_B": [1.0, 1.0, 0.0, 1.0],
    }
    best_action = reinforcement_value_update(observed_rewards)
    print(f"[Renforcement] Meilleure action estimée : {best_action}")
