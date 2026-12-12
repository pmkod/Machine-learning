"""Démonstration 3.32 : Méthodes spéciales (dunder) et dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field


class FeatureBatch:
    """Lot de vecteurs numériques implémentant des méthodes spéciales clés."""

    def __init__(self, batch_id: str, rows: list[list[float]]) -> None:
        self.batch_id = batch_id
        self.rows = rows

    def __repr__(self) -> str:
        """Représentation non ambiguë destinée aux développeurs et au débogage."""
        return f"FeatureBatch(batch_id={self.batch_id!r}, rows={self.rows!r})"

    def __str__(self) -> str:
        """Représentation lisible destinée à l'utilisateur final (logs, print)."""
        return f"Lot '{self.batch_id}' ({len(self)} échantillons)"

    def __len__(self) -> int:
        """Permet d'utiliser len(batch) et bool(batch)."""
        return len(self.rows)

    def __eq__(self, other: object) -> bool:
        """Compare deux lots par leur contenu plutôt que par leur adresse mémoire."""
        if not isinstance(other, FeatureBatch):
            return NotImplemented
        return self.batch_id == other.batch_id and self.rows == other.rows


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration immuable d'une expérience ML générée via @dataclass."""

    model_name: str
    learning_rate: float = 0.001
    epochs: int = 10
    tags: tuple[str, ...] = ("baseline",)


@dataclass
class RunTracker:
    """Suivi mutable d'une exécution utilisant default_factory pour une liste."""

    run_name: str
    losses: list[float] = field(default_factory=list)

    def log_loss(self, value: float) -> None:
        self.losses.append(value)


if __name__ == "__main__":
    batch_a = FeatureBatch("train_01", [[1.0, 2.0], [3.0, 4.0]])
    batch_b = FeatureBatch("train_01", [[1.0, 2.0], [3.0, 4.0]])

    print("str(batch_a)         :", str(batch_a))
    print("repr(batch_a)        :", repr(batch_a))
    print("len(batch_a)         :", len(batch_a))
    print("batch_a == batch_b   :", batch_a == batch_b)
    print("batch_a is batch_b   :", batch_a is batch_b)

    cfg1 = ExperimentConfig(model_name="logreg", learning_rate=0.01)
    cfg2 = ExperimentConfig(model_name="logreg", learning_rate=0.01)
    print("Dataclass repr       :", cfg1)
    print("cfg1 == cfg2         :", cfg1 == cfg2)

    # Preuve d'indépendance des listes créées avec default_factory
    run1 = RunTracker("run_a")
    run2 = RunTracker("run_b")
    run1.log_loss(0.82)
    run1.log_loss(0.61)
    print("run1                 :", run1)
    print("run2 (indépendant)   :", run2)
