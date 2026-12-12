"""Démonstration des types de données fondamentaux et des conversions en Python.

Illustre : int, float, str, bool, None, type(), isinstance(), conversions explicites,
précision des flottants (IEEE 754) et nettoyage d'un enregistrement brut type ML.
"""

import math


def inspect_value(label: str, value: object) -> None:
    """Affiche la valeur, sa représentation et son type exact."""
    print(f"{label:<22} | valeur={value!r:<12} | type={type(value).__name__}")


def parse_ml_record(
    raw_age: str,
    raw_score: str,
    raw_active: str,
    raw_note: str,
) -> dict[str, int | float | bool | str | None]:
    """Convertit des champs textuels bruts (ex. CSV) vers des types Python adaptés."""
    age = int(raw_age.strip())
    score = float(raw_score.strip())
    is_active = raw_active.strip().lower() == "true"
    cleaned_note = raw_note.strip()
    note: str | None = None if cleaned_note in ("", "NA", "null") else cleaned_note

    return {
        "age": age,
        "score": score,
        "is_active": is_active,
        "note": note,
    }


if __name__ == "__main__":
    print("=== 1. Les 5 types fondamentaux ===")
    epochs = 50
    learning_rate = 0.001
    model_name = "random_forest_v1"
    use_gpu = False
    early_stop_epoch = None

    inspect_value("epochs", epochs)
    inspect_value("learning_rate", learning_rate)
    inspect_value("model_name", model_name)
    inspect_value("use_gpu", use_gpu)
    inspect_value("early_stop_epoch", early_stop_epoch)

    print("\n=== 2. Particularités importantes ===")
    print(f"bool est un sous-type de int : isinstance(True, int) -> {isinstance(True, int)}")
    print(f"0.1 + 0.2 == 0.3             -> {0.1 + 0.2 == 0.3} (valeur réelle : {0.1 + 0.2!r})")
    print(f"math.isclose(0.1 + 0.2, 0.3) -> {math.isclose(0.1 + 0.2, 0.3)}")
    print(f"Test de None avec 'is'       -> {early_stop_epoch is None}")

    print("\n=== 3. Conversions explicites (casting) ===")
    print(f"int('42')      -> {int('42')!r}")
    print(f"int(3.9)       -> {int(3.9)!r} (troncature vers zéro, pas d'arrondi)")
    print(f"float('0.75')  -> {float('0.75')!r}")
    print(f"str(100)       -> {str(100)!r}")
    print(f"bool('False')  -> {bool('False')!r} (chaîne non vide = True !)")
    print(f"bool('')       -> {bool('')!r}")

    print("\n=== 4. Exemple orienté ML : typage d'une ligne brute ===")
    record = parse_ml_record(" 29 ", "0.875", "True", "NA")
    for key, val in record.items():
        inspect_value(key, val)
