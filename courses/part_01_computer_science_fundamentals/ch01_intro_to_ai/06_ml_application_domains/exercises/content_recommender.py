"""Système de recommandation minimal basé sur le contenu (similarité cosinus)."""

import math

# Profils d'articles décrits par 4 thèmes : [python, ml, math, web]
CATALOG: dict[str, list[float]] = {
    "Intro à Python": [1.0, 0.2, 0.1, 0.4],
    "Algèbre linéaire pour le ML": [0.2, 0.9, 1.0, 0.0],
    "Construire une API web": [0.7, 0.1, 0.0, 1.0],
    "Fondamentaux du Machine Learning": [0.5, 1.0, 0.7, 0.0],
}


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Calcule la similarité cosinus entre deux vecteurs (entre 0 et 1 ici)."""
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def recommend(user_profile: list[float], catalog: dict[str, list[float]], top_k: int = 2) -> list[tuple[str, float]]:
    """Retourne les top_k éléments les plus proches du profil utilisateur."""
    scored = [
        (title, cosine_similarity(user_profile, features))
        for title, features in catalog.items()
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


if __name__ == "__main__":
    # Utilisateur intéressé surtout par le ML et les maths, un peu par Python
    learner_profile = [0.4, 1.0, 0.8, 0.0]

    print("Top recommandations pour le profil [python=0.4, ml=1.0, math=0.8, web=0.0] :")
    for rank, (title, score) in enumerate(recommend(learner_profile, CATALOG, top_k=3), start=1):
        print(f"  {rank}. {title} (similarité = {score:.3f})")
