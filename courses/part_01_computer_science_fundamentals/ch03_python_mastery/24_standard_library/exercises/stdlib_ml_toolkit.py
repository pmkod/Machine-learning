"""Tour d'horizon de 5 modules clés de la bibliothèque standard Python."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import itertools
import math
import random


def demo_math() -> None:
    """Exemples de calculs courants en ML (sigmoïde, log-loss élémentaire)."""
    z = 1.5
    sigmoid = 1.0 / (1.0 + math.exp(-z))
    log_loss_pos = -math.log(sigmoid)
    print(f"[math] sigmoid({z}) = {sigmoid:.4f} | -log(p) = {log_loss_pos:.4f}")


def demo_random() -> None:
    """Split train/validation reproductible grâce à une graine (seed) fixe."""
    rng = random.Random(42)
    dataset = [f"sample_{i}" for i in range(1, 9)]
    shuffled = dataset.copy()
    rng.shuffle(shuffled)
    train_set, val_set = shuffled[:6], shuffled[6:]
    print(f"[random] train ({len(train_set)}) : {train_set}")
    print(f"[random] val   ({len(val_set)}) : {val_set}")


def demo_datetime() -> None:
    """Horodatage ISO 8601 en UTC pour tracer un run d'expérience."""
    run_start = datetime(2026, 1, 15, 14, 30, 0, tzinfo=timezone.utc)
    run_end = datetime(2026, 1, 15, 14, 42, 30, tzinfo=timezone.utc)
    duration = run_end - run_start
    print(f"[datetime] Début UTC : {run_start.isoformat()} | Durée : {duration}")


def demo_collections() -> None:
    """Comptage de classes avec Counter et regroupement avec defaultdict."""
    labels = ["cat", "dog", "cat", "bird", "cat", "dog"]
    class_counts = Counter(labels)
    print(f"[collections] Distribution : {dict(class_counts)} | Majoritaire : {class_counts.most_common(1)[0]}")

    metrics_by_model: defaultdict[str, list[float]] = defaultdict(list)
    for model, score in [("logreg", 0.81), ("rf", 0.88), ("logreg", 0.83), ("rf", 0.90)]:
        metrics_by_model[model].append(score)
    print(f"[collections] Scores regroupés : {dict(metrics_by_model)}")


def demo_itertools() -> None:
    """Génération d'une grille d'hyperparamètres (grid search) avec product."""
    learning_rates = [0.01, 0.1]
    max_depths = [3, 5]
    grid = list(itertools.product(learning_rates, max_depths))
    print(f"[itertools] Grille ({len(grid)} combinaisons) : {grid}")


if __name__ == "__main__":
    demo_math()
    demo_random()
    demo_datetime()
    demo_collections()
    demo_itertools()
