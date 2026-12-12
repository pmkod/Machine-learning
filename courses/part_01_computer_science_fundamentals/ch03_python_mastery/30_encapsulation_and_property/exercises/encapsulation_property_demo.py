"""Démonstration 3.30 : Encapsulation, conventions de visibilité et @property."""

from __future__ import annotations

import math


class TrainingConfig:
    """Configuration d'entraînement protégée par validation via @property."""

    def __init__(
        self,
        learning_rate: float,
        batch_size: int,
        dataset_size: int,
        api_secret: str = "dev-token",
    ) -> None:
        # Utilisation des setters dès __init__ pour garantir des invariants valides
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self._dataset_size = dataset_size  # Convention : attribut interne (_protégé)
        self.__api_secret = api_secret     # Name mangling (__privé)

    @property
    def learning_rate(self) -> float:
        """Taux d'apprentissage (strictement compris entre 0 et 1)."""
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        if not (0.0 < value <= 1.0):
            raise ValueError(
                f"learning_rate invalide ({value}) : doit être dans ]0, 1]."
            )
        self._learning_rate = float(value)

    @property
    def batch_size(self) -> int:
        """Taille de mini-lot (entier strictement positif)."""
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(
                f"batch_size invalide ({value}) : doit être un entier > 0."
            )
        self._batch_size = value

    @property
    def steps_per_epoch(self) -> int:
        """Propriété calculée en lecture seule (aucun setter défini)."""
        return math.ceil(self._dataset_size / self._batch_size)

    def masked_secret(self) -> str:
        """Expose une version masquée de l'attribut avec name mangling."""
        return f"***{self.__api_secret[-4:]}"


if __name__ == "__main__":
    cfg = TrainingConfig(learning_rate=0.001, batch_size=32, dataset_size=1000)
    print(f"LR initial         : {cfg.learning_rate}")
    print(f"Batch size         : {cfg.batch_size}")
    print(f"Steps / epoch      : {cfg.steps_per_epoch}")
    print(f"Secret masqué      : {cfg.masked_secret()}")

    # Modification contrôlée via le setter
    cfg.batch_size = 64
    print(f"Nouveau batch size : {cfg.batch_size} -> Steps / epoch : {cfg.steps_per_epoch}")

    # Tentative d'affectation invalide bloquée par le setter
    try:
        cfg.learning_rate = -0.5
    except ValueError as err:
        print(f"Validation bloquée : {err}")

    # Tentative de modification d'une propriété en lecture seule
    try:
        cfg.steps_per_epoch = 10  # type: ignore[misc]
    except AttributeError as err:
        print(f"Lecture seule      : {err}")

    # Illustration du name mangling (ce n'est pas une vraie sécurité cryptographique)
    print("Accès direct __api_secret :", hasattr(cfg, "__api_secret"))
    print("Nom transformé (mangled)  :", hasattr(cfg, "_TrainingConfig__api_secret"))
