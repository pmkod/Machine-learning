"""Exploration des concepts clés d'un système d'exploitation avec Python.

Démontre : processus (PID/PPID), variables d'environnement, sous-processus,
codes de retour et chemins portables.
"""

import os
from pathlib import Path
import platform
import subprocess
import sys


def inspect_current_process() -> None:
    """Affiche les informations de base du processus Python courant."""
    print("=== 1. Processus courant ===")
    print(f"Système d'exploitation : {platform.system()} ({platform.machine()})")
    print(f"PID du processus       : {os.getpid()}")
    print(f"PPID (processus parent): {os.getppid()}")
    print(f"Répertoire courant     : {Path.cwd().name}")


def demo_subprocess_and_env() -> None:
    """Lance un processus enfant avec une variable d'environnement dédiée."""
    print("\n=== 2. Processus enfant et variables d'environnement ===")
    # On copie l'environnement actuel et on ajoute une variable pour l'enfant seul
    child_env = os.environ.copy()
    child_env["ML_RUN_MODE"] = "training"

    child_code = (
        "import os; "
        "print(f'Enfant PID={os.getpid()}, parent={os.getppid()}, "
        "ML_RUN_MODE={os.environ.get(\"ML_RUN_MODE\")}')"
    )

    completed = subprocess.run(
        [sys.executable, "-c", child_code],
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )

    print(f"Sortie standard enfant : {completed.stdout.strip()}")
    print(f"Code de retour (exit)  : {completed.returncode} (0 = succès)")
    print(f"ML_RUN_MODE côté parent: {os.environ.get('ML_RUN_MODE', '<non défini>')}")


def demo_exit_code_error() -> None:
    """Montre comment un processus signale une erreur via son code de retour."""
    print("\n=== 3. Signalement d'erreur via code de retour ===")
    failed = subprocess.run(
        [sys.executable, "-c", "import sys; sys.stderr.write('Fichier manquant\\n'); sys.exit(2)"],
        capture_output=True,
        text=True,
        check=False,
    )
    print(f"Code de retour : {failed.returncode} (non nul = erreur)")
    print(f"Sortie d'erreur: {failed.stderr.strip()}")


def demo_portable_paths() -> None:
    """Construit un chemin indépendant du système (Windows vs Linux/macOS)."""
    print("\n=== 4. Chemins portables avec pathlib ===")
    dataset_path = Path("data") / "raw" / "train.csv"
    print(f"Chemin construit : {dataset_path}")
    print(f"Nom du fichier   : {dataset_path.name} (extension : {dataset_path.suffix})")


if __name__ == "__main__":
    inspect_current_process()
    demo_subprocess_and_env()
    demo_exit_code_error()
    demo_portable_paths()
