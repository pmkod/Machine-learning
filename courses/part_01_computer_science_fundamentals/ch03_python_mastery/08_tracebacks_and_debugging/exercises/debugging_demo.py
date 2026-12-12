"""Démonstration de la lecture d'un traceback et des premières techniques de débogage.

Illustre : anatomie d'un traceback réel (pile d'appels + type d'exception),
diagnostic d'un bug de type fréquent, version corrigée et assertions d'invariants.
"""

import traceback


def compute_mean_buggy(values: list) -> float:
    """Version volontairement buggée : échoue si un élément est une chaîne."""
    total = 0.0
    for val in values:
        total += val  # TypeError si val est un str !
    return total / len(values)


def compute_mean_safe(values: list[str | int | float], debug: bool = False) -> float:
    """Version robuste : convertit explicitement et vérifie les invariants."""
    assert len(values) > 0, "La liste 'values' ne doit pas être vide."

    numeric_values: list[float] = []
    for index, raw_val in enumerate(values):
        converted = float(raw_val)
        if debug:
            print(f"[DEBUG] index={index} | {raw_val=!r} ({type(raw_val).__name__}) -> {converted}")
        numeric_values.append(converted)

    mean_value = sum(numeric_values) / len(numeric_values)
    assert isinstance(mean_value, float)
    return mean_value


def run_buggy_pipeline(raw_scores: list) -> float:
    """Fonction intermédiaire pour illustrer une pile d'appels sur 2 niveaux."""
    return compute_mean_buggy(raw_scores)


if __name__ == "__main__":
    raw_scores = [0.80, "0.90", 0.85]  # Donnée sale typique (un str glissé dans des floats)

    print("=== 1. Capture d'un traceback réel ===")
    try:
        run_buggy_pipeline(raw_scores)
    except TypeError:
        print(traceback.format_exc().strip())

    print("\n=== 2. Débogage ciblé et version corrigée ===")
    mean_score = compute_mean_safe(raw_scores, debug=True)
    print(f"Moyenne calculée proprement : {mean_score:.4f}")
