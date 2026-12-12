"""Démonstration 3.29 : Classes, objets, attributs et méthodes (__init__, self)."""

from __future__ import annotations

import math


class StandardScaler:
    """Normalise une variable numérique (moyenne = 0, écart-type = 1).

    Inspiré de l'interface fit/transform de scikit-learn.
    """

    # Attribut de classe partagé par toutes les instances
    DEFAULT_EPS: float = 1e-8

    def __init__(self, feature_name: str) -> None:
        # Attributs d'instance propres à chaque objet créé
        self.feature_name: str = feature_name
        self.mean_: float | None = None
        self.std_: float | None = None
        self.is_fitted: bool = False

    def fit(self, values: list[float]) -> StandardScaler:
        """Calcule la moyenne et l'écart-type sur les données d'entraînement."""
        if not values:
            raise ValueError("Impossible d'ajuster le scaler sur une liste vide.")

        n = len(values)
        self.mean_ = sum(values) / n
        variance = sum((x - self.mean_) ** 2 for x in values) / n
        self.std_ = math.sqrt(variance)
        self.is_fitted = True
        return self

    def transform(self, values: list[float]) -> list[float]:
        """Applique la standardisation avec les paramètres appris dans fit()."""
        if not self.is_fitted or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Le scaler doit être ajusté avec fit() avant transform().")

        denom = self.std_ if self.std_ > self.DEFAULT_EPS else 1.0
        return [round((x - self.mean_) / denom, 3) for x in values]

    def summary(self) -> str:
        """Retourne un résumé lisible de l'état interne de l'objet."""
        if not self.is_fitted:
            return f"StandardScaler('{self.feature_name}') [non ajusté]"
        return (
            f"StandardScaler('{self.feature_name}') "
            f"[mean_={self.mean_:.2f}, std_={self.std_:.2f}]"
        )


if __name__ == "__main__":
    # Deux instances indépendantes de la même classe
    age_scaler = StandardScaler("age")
    salary_scaler = StandardScaler("salary_k")

    print("Avant fit :", age_scaler.summary())

    age_train = [20.0, 30.0, 40.0, 50.0]
    salary_train = [35.0, 45.0, 55.0, 65.0]

    age_scaler.fit(age_train)
    salary_scaler.fit(salary_train)

    print("Après fit :", age_scaler.summary())
    print("Après fit :", salary_scaler.summary())

    # Transformation de nouvelles données (validation/test) avec les stats du train
    print("Age normalisé (test)    :", age_scaler.transform([25.0, 35.0, 55.0]))
    print("Salaire normalisé (test):", salary_scaler.transform([40.0, 50.0, 70.0]))
    print("Même objet en mémoire ? :", age_scaler is salary_scaler)
    print("Attribut de classe EPS  :", StandardScaler.DEFAULT_EPS)
