"""Démonstration des compréhensions de listes, dictionnaires et ensembles.

Illustre des opérations courantes de prétraitement de données (nettoyage,
construction d'un vocabulaire, filtrage de métriques et aplatissement).
"""


def build_vocabulary(documents: list[list[str]]) -> tuple[dict[str, int], dict[int, str]]:
    """Construit les tables token -> id et id -> token à partir de documents tokenisés."""
    # Compréhension imbriquée + ensemble : dédoublonnage en une expression lisible
    unique_tokens = {
        token.lower()
        for doc in documents
        for token in doc
        if token.isalpha()
    }
    sorted_tokens = sorted(unique_tokens)

    # Compréhensions de dictionnaires
    token_to_id = {token: idx for idx, token in enumerate(sorted_tokens)}
    id_to_token = {idx: token for token, idx in token_to_id.items()}
    return token_to_id, id_to_token


if __name__ == "__main__":
    # 1. Compréhension de liste : filtrage + transformation
    raw_ages = [25, -3, 42, None, 19, 130, 34]
    valid_ages = [age for age in raw_ages if age is not None and 0 <= age <= 120]
    print(f"Âges valides : {valid_ages}")

    # 2. Expression conditionnelle (if/else) dans une compréhension de liste
    scores = [0.12, 0.85, 0.49, 0.73]
    predictions = [1 if score >= 0.5 else 0 for score in scores]
    print(f"Prédictions binaires : {predictions}")

    # 3. Compréhension de dictionnaire : filtrage de métriques
    metrics = {"accuracy": 0.91, "f1": 0.88, "loss": 0.24, "precision": 0.90}
    high_metrics = {
        name: round(val * 100, 1)
        for name, val in metrics.items()
        if name != "loss"
    }
    print(f"Métriques en pourcentage : {high_metrics}")

    # 4. Compréhension d'ensemble + dictionnaire : vocabulaire NLP minimal
    corpus = [
        ["Python", "est", "rapide", "!"],
        ["python", "pour", "le", "ML", "2026"],
    ]
    tok2id, id2tok = build_vocabulary(corpus)
    print(f"Vocabulaire (token -> id) : {tok2id}")
    print(f"Inverse (id -> token) : {id2tok}")
