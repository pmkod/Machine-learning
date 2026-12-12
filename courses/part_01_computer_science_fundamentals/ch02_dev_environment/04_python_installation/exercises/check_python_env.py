"""Diagnostic de l'environnement Python actif.

Répond aux questions essentielles avant de lancer un projet ML :
- Quelle version de Python tourne ?
- Quel binaire exact est exécuté ?
- Est-on isolé dans un environnement virtuel (venv / conda) ?
- Où Python cherche-t-il les bibliothèques installées ?
"""

import os
from pathlib import Path
import site
import sys


def is_in_virtualenv() -> bool:
    """Détecte si l'interpréteur courant s'exécute dans un venv ou virtualenv."""
    return sys.prefix != sys.base_prefix or hasattr(sys, "real_prefix")


def get_environment_report() -> dict[str, object]:
    """Collecte les métadonnées clés de l'environnement Python actif."""
    version_info = sys.version_info
    venv_active = is_in_virtualenv()
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    site_packages = site.getsitepackages() if hasattr(site, "getsitepackages") else []

    return {
        "python_version": f"{version_info.major}.{version_info.minor}.{version_info.micro}",
        "executable": sys.executable,
        "in_virtualenv": venv_active,
        "conda_env": conda_env,
        "prefix": sys.prefix,
        "base_prefix": sys.base_prefix,
        "site_packages_count": len(site_packages),
        "first_site_packages": site_packages[0] if site_packages else "<indisponible>",
        "sys_path_entries": len(sys.path),
    }


def print_report(report: dict[str, object]) -> None:
    """Affiche un diagnostic lisible pour vérifier l'isolation de l'environnement."""
    print("=== Diagnostic de l'environnement Python ===")
    print(f"Version Python       : {report['python_version']}")
    print(f"Exécutable actif     : {report['executable']}")
    print(f"Dans un venv ?       : {'OUI' if report['in_virtualenv'] else 'NON (Python global/système)'}")
    if report["conda_env"]:
        print(f"Environnement Conda  : {report['conda_env']}")
    print(f"Préfixe actif        : {report['prefix']}")
    print(f"Dossier site-packages: {Path(str(report['first_site_packages'])).name}")
    print(f"Entrées dans sys.path: {report['sys_path_entries']}")

    if not report["in_virtualenv"] and not report["conda_env"]:
        print(
            "\n[CONSEIL] Aucun environnement virtuel détecté. "
            "Créez-en un avec : python3 -m venv .venv"
        )


if __name__ == "__main__":
    print_report(get_environment_report())
