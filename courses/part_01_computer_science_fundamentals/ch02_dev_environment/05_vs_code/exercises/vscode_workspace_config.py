"""Génération d'une configuration VS Code propre et cible d'exercice pour le débogueur.

Par défaut, le script affiche la configuration JSON recommandée sans écrire
sur le disque (mode aperçu). Utilise uniquement la bibliothèque standard Python 3.
"""

import json


def build_vscode_settings(interpreter_path: str = "${workspaceFolder}/.venv/bin/python") -> dict:
    """Construit un dictionnaire minimal de paramètres .vscode/settings.json pour Python."""
    return {
        "python.defaultInterpreterPath": interpreter_path,
        "python.terminal.activateEnvironment": True,
        "editor.formatOnSave": True,
        "editor.rulers": [88, 100],
        "files.trimTrailingWhitespace": True,
        "files.insertFinalNewline": True,
        "python.testing.pytestEnabled": True,
    }


def normalize_scores(scores: list[float]) -> list[float]:
    """Normalise une liste de scores dans [0, 1] via normalisation min-max.

    Fonction idéale pour s'entraîner au débogueur VS Code (point d'arrêt sur
    la boucle, inspection de `min_val`, `max_val` et `span`).
    """
    if not scores:
        return []

    min_val = min(scores)
    max_val = max(scores)
    span = max_val - min_val

    if span == 0:
        return [0.0 for _ in scores]

    normalized: list[float] = []
    for score in scores:
        scaled = (score - min_val) / span
        normalized.append(round(scaled, 4))
    return normalized


if __name__ == "__main__":
    settings = build_vscode_settings()
    print("=== Exemple de .vscode/settings.json recommandé ===")
    print(json.dumps(settings, indent=2, ensure_ascii=False))

    raw_scores = [12.0, 15.5, 18.0, 20.0]
    scaled_scores = normalize_scores(raw_scores)
    print("\n=== Test de la fonction cible pour le débogueur ===")
    print(f"Scores bruts      : {raw_scores}")
    print(f"Scores normalisés : {scaled_scores}")
