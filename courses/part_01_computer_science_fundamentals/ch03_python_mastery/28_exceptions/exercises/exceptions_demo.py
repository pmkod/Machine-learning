"""Gestion des exceptions (try/except/else/finally) et levée d'erreurs (raise)."""

import json
from pathlib import Path
import tempfile


class ConfigValidationError(ValueError):
    """Erreur métier levée lorsqu'une configuration ML est invalide."""


def load_training_config(config_path: Path) -> dict[str, float]:
    """Charge et valide une configuration d'entraînement JSON."""
    if not config_path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {config_path.name}")

    try:
        raw_text = config_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"JSON mal formé dans {config_path.name}") from exc

    learning_rate = data.get("learning_rate")
    if not isinstance(learning_rate, (int, float)) or not (0 < learning_rate <= 1):
        raise ConfigValidationError(
            f"learning_rate invalide ({learning_rate!r}) : doit être dans ]0, 1]."
        )

    return {"learning_rate": float(learning_rate)}


def run_check(label: str, path: Path) -> None:
    """Illustre le cycle complet try / except / else / finally."""
    print(f"\n--- Test : {label} ---")
    try:
        config = load_training_config(path)
    except FileNotFoundError as exc:
        print(f"[ERREUR FICHIER] {exc}")
    except ConfigValidationError as exc:
        print(f"[ERREUR CONFIG] {exc}")
        if exc.__cause__ is not None:
            print(f"  Cause technique : {type(exc.__cause__).__name__}")
    else:
        # Exécuté uniquement si aucune exception n'a été levée dans `try`
        print(f"[SUCCÈS] Configuration valide : {config}")
    finally:
        # Exécuté dans tous les cas (succès ou erreur)
        print("[FINALLY] Fin de la vérification.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)

        valid_path = root / "valid.json"
        valid_path.write_text('{"learning_rate": 0.01}', encoding="utf-8")

        broken_json_path = root / "broken.json"
        broken_json_path.write_text('{"learning_rate": 0.01', encoding="utf-8")

        bad_lr_path = root / "bad_lr.json"
        bad_lr_path.write_text('{"learning_rate": -0.5}', encoding="utf-8")

        missing_path = root / "missing.json"

        run_check("configuration valide", valid_path)
        run_check("fichier absent", missing_path)
        run_check("JSON corrompu", broken_json_path)
        run_check("hyperparamètre invalide", bad_lr_path)
