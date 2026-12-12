"""Manipulation de CSV et JSON en Python pur (bibliothèque standard)."""

import csv
import json
from pathlib import Path
import tempfile


def save_experiments_csv(csv_path: Path, rows: list[dict[str, object]]) -> None:
    """Enregistre une liste d'expériences dans un fichier CSV."""
    fieldnames = ["run_id", "model", "f1_score", "train_seconds"]
    with open(csv_path, mode="w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_experiments_csv(csv_path: Path) -> list[dict[str, object]]:
    """Charge un CSV et convertit explicitement les colonnes numériques."""
    parsed_rows: list[dict[str, object]] = []
    with open(csv_path, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            parsed_rows.append(
                {
                    "run_id": int(row["run_id"]),
                    "model": row["model"],
                    "f1_score": float(row["f1_score"]),
                    "train_seconds": float(row["train_seconds"]),
                }
            )
    return parsed_rows


def export_summary_json(json_path: Path, experiments: list[dict[str, object]]) -> None:
    """Calcule un résumé et l'enregistre au format JSON lisible."""
    best_run = max(experiments, key=lambda item: float(item["f1_score"]))
    mean_f1 = sum(float(item["f1_score"]) for item in experiments) / len(experiments)

    summary = {
        "total_runs": len(experiments),
        "mean_f1": round(mean_f1, 4),
        "best_run": best_run,
        "notes": "Évaluation sur le jeu de validation",
    }

    with open(json_path, mode="w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    sample_runs = [
        {"run_id": 1, "model": "logistic_regression", "f1_score": 0.812, "train_seconds": 1.4},
        {"run_id": 2, "model": "random_forest", "f1_score": 0.874, "train_seconds": 8.9},
        {"run_id": 3, "model": "gradient_boosting", "f1_score": 0.891, "train_seconds": 14.2},
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)
        csv_file = root / "experiments.csv"
        json_file = root / "summary.json"

        save_experiments_csv(csv_file, sample_runs)
        loaded_runs = load_experiments_csv(csv_file)
        print(f"Expériences chargées depuis CSV : {len(loaded_runs)}")
        print(f"Type de f1_score après conversion : {type(loaded_runs[0]['f1_score']).__name__}")

        export_summary_json(json_file, loaded_runs)
        with open(json_file, mode="r", encoding="utf-8") as file:
            summary_loaded = json.load(file)

        print("\nRésumé relu depuis JSON :")
        print(json.dumps(summary_loaded, indent=2, ensure_ascii=False))
