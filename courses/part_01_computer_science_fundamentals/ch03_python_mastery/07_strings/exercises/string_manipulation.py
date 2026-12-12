"""Démonstration de la manipulation de chaînes de caractères en Python.

Illustre : indexation, slicing, immutabilité, méthodes courantes
(strip, lower, replace, split, join) et formatage avancé avec f-strings.
"""


def normalize_text(raw_text: str) -> str:
    """Nettoie un texte brut (espaces superflus, casse, ponctuation simple)."""
    cleaned = raw_text.strip().lower()
    cleaned = cleaned.replace("!", "").replace(",", "")
    tokens = cleaned.split()
    return " ".join(tokens)


def format_experiment_row(
    model_name: str,
    accuracy: float,
    loss: float,
    n_samples: int,
) -> str:
    """Formate une ligne de tableau de métriques avec des f-strings."""
    return f"{model_name:<18} | acc={accuracy:>6.1%} | loss={loss:>6.4f} | n={n_samples:>8,}"


if __name__ == "__main__":
    print("=== 1. Indexation et slicing ===")
    tag = "resnet50_v2"
    print(f"Chaîne complète : {tag!r} (longueur={len(tag)})")
    print(f"Premier / dernier caractère : {tag[0]!r} / {tag[-1]!r}")
    print(f"Préfixe tag[:6]  : {tag[:6]!r}")
    print(f"Suffixe tag[-2:] : {tag[-2:]!r}")
    print(f"Inversion [::-1] : {tag[::-1]!r}")

    print("\n=== 2. Nettoyage de texte (pipeline NLP minimal) ===")
    raw_review = "   Super   MODÈLE,   très Rapide !   "
    normalized = normalize_text(raw_review)
    print(f"Brut     : {raw_review!r}")
    print(f"Nettoyé  : {normalized!r}")
    print(f"Tokens   : {normalized.split()}")
    print(f"Contient 'rapide' : {'rapide' in normalized}")

    print("\n=== 3. Formatage avec f-strings ===")
    print(format_experiment_row("baseline_logreg", 0.842, 0.4123, 12500))
    print(format_experiment_row("xgboost_tuned", 0.9185, 0.2317, 12500))
    epoch = 3
    print(f"Debug f-string : {epoch=}, {normalized=}")
