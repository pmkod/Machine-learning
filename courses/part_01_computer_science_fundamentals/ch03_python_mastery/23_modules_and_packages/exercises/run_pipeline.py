"""Script principal qui importe des fonctions depuis le module voisin ml_utils."""

import ml_utils
from ml_utils import mean_absolute_error, min_max_scale


def run_demo() -> None:
    """Exécute un mini-pipeline utilisant le module ml_utils."""
    raw_features = [15.0, 25.0, 35.0, 55.0]
    scaled = min_max_scale(raw_features)

    y_true = [100.0, 150.0, 200.0]
    y_pred = [110.0, 140.0, 195.0]
    mae = mean_absolute_error(y_true, y_pred)

    print(f"[run_pipeline] __name__ du script principal : {__name__!r}")
    print(f"[run_pipeline] __name__ du module importé   : {ml_utils.__name__!r}")
    print(f"Features normalisées : {[round(x, 3) for x in scaled]}")
    print(f"MAE calculée         : {mae:.2f}")


if __name__ == "__main__":
    run_demo()
