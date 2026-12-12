"""Diagnostic minimal d'environnement ML et démonstration de reproductibilité."""

import importlib.util
import json
import platform
import random
import sys

ML_PACKAGES = ("numpy", "pandas", "sklearn", "torch")


def check_installed_packages(packages: tuple[str, ...]) -> dict[str, bool]:
    """Vérifie si les bibliothèques ML courantes sont disponibles dans l'environnement actif."""
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in packages}


def reproducible_sample(seed: int = 42, size: int = 5) -> list[int]:
    """Génère un tirage reproductible grâce à une graine aléatoire locale."""
    rng = random.Random(seed)
    return [rng.randint(1, 100) for _ in range(size)]


if __name__ == "__main__":
    report = {
        "python_version": sys.version.split()[0],
        "platform": platform.system(),
        "packages_detected": check_installed_packages(ML_PACKAGES),
        "run_1_seed_42": reproducible_sample(seed=42),
        "run_2_seed_42": reproducible_sample(seed=42),
        "reproducible": reproducible_sample(seed=42) == reproducible_sample(seed=42),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
