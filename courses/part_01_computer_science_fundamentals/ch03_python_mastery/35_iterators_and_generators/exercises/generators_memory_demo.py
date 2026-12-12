"""Démonstration des itérateurs, générateurs (yield) et de l'empreinte mémoire.

Compare une approche matérialisée en mémoire (list) et un pipeline paresseux
(générateurs) sur un flux simulé de données, avec mesure via tracemalloc.
"""

from collections.abc import Iterator
import tracemalloc


def stream_sensor_readings(n_samples: int) -> Iterator[tuple[int, float]]:
    """Simule un flux de mesures de capteurs générées à la volée."""
    for sample_id in range(n_samples):
        # Quelques valeurs aberrantes (négatives) simulées tous les 10 échantillons
        value = -1.0 if sample_id % 10 == 0 else (sample_id % 100) * 0.5
        yield sample_id, value


def filter_valid_readings(
    readings: Iterator[tuple[int, float]],
) -> Iterator[tuple[int, float]]:
    """Filtre les mesures invalides sans stocker le flux en mémoire."""
    for sample_id, value in readings:
        if value >= 0.0:
            yield sample_id, value


def batch_iterator(
    items: Iterator[tuple[int, float]], batch_size: int
) -> Iterator[list[tuple[int, float]]]:
    """Regroupe un flux d'éléments en mini-lots (mini-batches) de taille fixe."""
    batch: list[tuple[int, float]] = []
    for item in items:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def measure_peak_memory_kb(fn) -> tuple[float, float]:
    """Exécute fn() et retourne (résultat, pic mémoire en Ko)."""
    tracemalloc.start()
    result = fn()
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak_bytes / 1024.0


if __name__ == "__main__":
    N = 100_000

    # Approche 1 : tout charger en liste avant de sommer
    def eager_sum() -> float:
        data = [(i, -1.0 if i % 10 == 0 else (i % 100) * 0.5) for i in range(N)]
        valid = [val for _, val in data if val >= 0.0]
        return sum(valid)

    # Approche 2 : pipeline de générateurs (streaming)
    def lazy_sum() -> float:
        raw = stream_sensor_readings(N)
        valid = filter_valid_readings(raw)
        return sum(val for _, val in valid)

    eager_res, eager_kb = measure_peak_memory_kb(eager_sum)
    lazy_res, lazy_kb = measure_peak_memory_kb(lazy_sum)

    print(f"Résultat identique : {eager_res == lazy_res} (somme = {lazy_res:,.1f})")
    print(f"Pic mémoire (liste matérialisée) : {eager_kb:,.1f} Ko")
    print(f"Pic mémoire (pipeline générateur): {lazy_kb:,.1f} Ko")

    # Démonstration des mini-batches + épuisement d'un générateur
    mini_stream = filter_valid_readings(stream_sensor_readings(8))
    batches = list(batch_iterator(mini_stream, batch_size=3))
    print(f"\nMini-batches générés (taille 3) : {batches}")
    print(f"Deuxième lecture du même générateur : {list(mini_stream)}")
