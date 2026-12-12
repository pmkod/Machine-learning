"""Démonstration 3.31 : Héritage, composition et polymorphisme."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseTransform(ABC):
    """Classe de base abstraite définissant le contrat d'un transformateur."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def fit(self, values: list[float | None]) -> BaseTransform:
        """Apprend les paramètres sur le jeu d'entraînement."""

    @abstractmethod
    def transform(self, values: list[float | None]) -> list[float]:
        """Transforme une liste de valeurs."""

    def fit_transform(self, values: list[float | None]) -> list[float]:
        """Méthode concrète réutilisée par toutes les sous-classes."""
        self.fit(values)
        return self.transform(values)


class MeanImputer(BaseTransform):
    """Remplace les valeurs manquantes (None) par la moyenne du train."""

    def __init__(self) -> None:
        super().__init__(name="mean_imputer")
        self.fill_value_: float = 0.0

    def fit(self, values: list[float | None]) -> MeanImputer:
        valid = [v for v in values if v is not None]
        if not valid:
            raise ValueError("Aucune valeur non nulle pour calculer la moyenne.")
        self.fill_value_ = sum(valid) / len(valid)
        return self

    def transform(self, values: list[float | None]) -> list[float]:
        return [self.fill_value_ if v is None else float(v) for v in values]


class MinMaxScaler(BaseTransform):
    """Ramène les valeurs numériques dans l'intervalle [0, 1]."""

    def __init__(self) -> None:
        super().__init__(name="minmax_scaler")
        self.min_: float = 0.0
        self.max_: float = 1.0

    def fit(self, values: list[float | None]) -> MinMaxScaler:
        valid = [float(v) for v in values if v is not None]
        self.min_ = min(valid)
        self.max_ = max(valid)
        return self

    def transform(self, values: list[float | None]) -> list[float]:
        span = self.max_ - self.min_ or 1.0
        return [round((float(v) - self.min_) / span, 3) for v in values if v is not None]


class ClipOutliers:
    """Classe indépendante (sans hériter de BaseTransform) : duck typing."""

    def __init__(self, max_value: float) -> None:
        self.name = "clip_outliers"
        self.max_value = max_value

    def fit(self, values: list[float | None]) -> ClipOutliers:
        return self

    def transform(self, values: list[float | None]) -> list[float]:
        return [min(float(v), self.max_value) for v in values if v is not None]


class PreprocessingPipeline:
    """Composition : le pipeline *possède* des étapes au lieu d'en hériter."""

    def __init__(self, steps: list[object]) -> None:
        self.steps = steps

    def fit_transform(self, values: list[float | None]) -> list[float]:
        current: list[float | None] = list(values)
        for step in self.steps:
            # Polymorphisme : on appelle fit() et transform() sans tester le type
            step.fit(current)  # type: ignore[attr-defined]
            current = step.transform(current)  # type: ignore[attr-defined]
        return [float(v) for v in current if v is not None]

    def transform(self, values: list[float | None]) -> list[float]:
        current: list[float | None] = list(values)
        for step in self.steps:
            current = step.transform(current)  # type: ignore[attr-defined]
        return [float(v) for v in current if v is not None]


if __name__ == "__main__":
    train_data: list[float | None] = [10.0, None, 20.0, 30.0, 200.0]
    test_data: list[float | None] = [None, 15.0, 80.0]

    pipeline = PreprocessingPipeline(
        steps=[
            MeanImputer(),
            ClipOutliers(max_value=50.0),  # Fonctionne par polymorphisme (duck typing)
            MinMaxScaler(),
        ]
    )

    train_out = pipeline.fit_transform(train_data)
    test_out = pipeline.transform(test_data)

    print("Étapes du pipeline :", [getattr(s, "name") for s in pipeline.steps])
    print("Entrée train       :", train_data)
    print("Sortie train       :", train_out)
    print("Entrée test        :", test_data)
    print("Sortie test        :", test_out)
    print("MeanImputer est un BaseTransform :", isinstance(pipeline.steps[0], BaseTransform))
    print("ClipOutliers est un BaseTransform:", isinstance(pipeline.steps[1], BaseTransform))
