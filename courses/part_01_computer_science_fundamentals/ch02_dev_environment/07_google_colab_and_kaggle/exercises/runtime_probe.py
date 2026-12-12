"""Détection portable de l'environnement d'exécution (Local, Google Colab, Kaggle).

Illustre une bonne pratique d'ingénierie ML : adapter automatiquement les chemins
de données et de sorties selon l'environnement, sans coder en dur des chemins
propres à une seule machine.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class RuntimeConfig:
    """Configuration des répertoires selon l'environnement détecté."""

    environment: str
    data_dir: Path
    output_dir: Path
    is_ephemeral_disk: bool


def detect_environment(env_vars: Mapping[str, str] | None = None) -> RuntimeConfig:
    """Détecte si le code s'exécute sur Colab, Kaggle ou en local."""
    vars_map = os.environ if env_vars is None else env_vars

    if "COLAB_RELEASE_TAG" in vars_map or "COLAB_GPU" in vars_map:
        return RuntimeConfig(
            environment="google_colab",
            data_dir=Path("/content/drive/MyDrive/ml_data"),
            output_dir=Path("/content/drive/MyDrive/ml_outputs"),
            is_ephemeral_disk=True,
        )

    if "KAGGLE_KERNEL_RUN_TYPE" in vars_map:
        return RuntimeConfig(
            environment="kaggle",
            data_dir=Path("/kaggle/input"),
            output_dir=Path("/kaggle/working"),
            is_ephemeral_disk=True,
        )

    return RuntimeConfig(
        environment="local",
        data_dir=Path("data"),
        output_dir=Path("outputs"),
        is_ephemeral_disk=False,
    )


def format_report(config: RuntimeConfig) -> str:
    """Formate un résumé lisible de l'environnement."""
    disk_mode = "éphémère (sauvegarde externe requise)" if config.is_ephemeral_disk else "persistant"
    return (
        f"Environnement : {config.environment}\n"
        f"  - data_dir   : {config.data_dir}\n"
        f"  - output_dir : {config.output_dir}\n"
        f"  - Disque     : {disk_mode}"
    )


if __name__ == "__main__":
    print(f"Python {sys.version.split()[0]} | OS : {platform.system()} | CPU : {os.cpu_count()}")
    print()

    # 1. Détection sur la machine actuelle
    print("=== Détection réelle ===")
    print(format_report(detect_environment()))
    print()

    # 2. Simulation des environnements cloud pour vérifier la portabilité
    print("=== Simulations Colab & Kaggle ===")
    for label, simulated_env in [
        ("Simulation Colab", {"COLAB_RELEASE_TAG": "release-colab-2026"}),
        ("Simulation Kaggle", {"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}),
    ]:
        print(f"[{label}]")
        print(format_report(detect_environment(simulated_env)))
