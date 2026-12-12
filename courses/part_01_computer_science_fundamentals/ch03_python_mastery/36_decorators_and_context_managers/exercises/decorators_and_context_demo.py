"""Démonstration des décorateurs et gestionnaires de contexte personnalisés.

Illustre :
- un décorateur simple avec functools.wraps ;
- un décorateur paramétré (@retry) ;
- un gestionnaire de contexte basé sur une classe (TemporarySeed) ;
- un gestionnaire de contexte basé sur @contextmanager (timed_section).
"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import functools
import random
import time
from typing import Any, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


def log_call(func: F) -> F:
    """Décorateur qui journalise l'appel et la valeur de retour d'une fonction."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        result = func(*args, **kwargs)
        print(f"[log_call] {func.__name__}{args} -> {result}")
        return result

    return wrapper  # type: ignore[return-value]


def retry(max_attempts: int = 3) -> Callable[[F], F]:
    """Décorateur paramétré qui relance une fonction en cas de RuntimeError."""

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_error: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except RuntimeError as exc:
                    last_error = exc
                    print(f"[retry] Tentative {attempt}/{max_attempts} échouée : {exc}")
            assert last_error is not None
            raise last_error

        return wrapper  # type: ignore[return-value]

    return decorator


class TemporarySeed:
    """Gestionnaire de contexte qui fixe temporairement la graine de random."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._saved_state: tuple[Any, ...] | None = None

    def __enter__(self) -> "TemporarySeed":
        self._saved_state = random.getstate()
        random.seed(self.seed)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self._saved_state is not None:
            random.setstate(self._saved_state)
        # Retourner False laisse toute exception se propager normalement
        return False


@contextmanager
def timed_section(label: str) -> Iterator[None]:
    """Mesure la durée d'un bloc même si une exception survient."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        print(f"[timer] {label} terminé en {elapsed_ms:.2f} ms")


@log_call
def compute_f1(precision: float, recall: float) -> float:
    """Calcule le score F1 à partir de la précision et du rappel."""
    return round(2 * precision * recall / (precision + recall), 4)


if __name__ == "__main__":
    # 1. Décorateur simple + vérification de functools.wraps
    score = compute_f1(0.8, 0.9)
    print(f"Métadonnées préservées : name={compute_f1.__name__!r}, doc={compute_f1.__doc__!r}\n")

    # 2. Décorateur paramétré @retry
    attempts_state = {"count": 0}

    @retry(max_attempts=3)
    def flaky_download() -> str:
        attempts_state["count"] += 1
        if attempts_state["count"] < 3:
            raise RuntimeError("connexion interrompue")
        return "dataset.csv téléchargé"

    print(f"Résultat final : {flaky_download()}\n")

    # 3. Gestionnaire de contexte par classe : graine temporaire reproductible
    with TemporarySeed(42):
        draw_1 = [random.randint(1, 100) for _ in range(4)]
    with TemporarySeed(42):
        draw_2 = [random.randint(1, 100) for _ in range(4)]
    print(f"Tirage reproductible 1 : {draw_1}")
    print(f"Tirage reproductible 2 : {draw_2}")
    print(f"Identiques : {draw_1 == draw_2}\n")

    # 4. Gestionnaire de contexte par @contextmanager
    with timed_section("somme de 50 000 carrés"):
        total = sum(i * i for i in range(50_000))
    print(f"Somme calculée : {total}")
