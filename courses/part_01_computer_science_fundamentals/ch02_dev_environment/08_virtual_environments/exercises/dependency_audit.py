"""Inspection de l'environnement Python actif et audit d'un fichier requirements.txt.

Vérifie :
1. Si l'interpréteur courant tourne dans un environnement virtuel (venv).
2. Si les dépendances déclarées ont des versions strictement figées (==)
   et s'il existe des doublons dans la liste.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass

REQUIREMENT_PATTERN = re.compile(
    r"^(?P<name>[A-Za-z0-9_.-]+)(?P<spec>(==|>=|<=|~=|!=|>|<)[^\s]+)?$"
)


@dataclass(frozen=True)
class DependencyReport:
    """Résultat d'analyse d'un bloc de dépendances."""

    pinned: list[str]
    unpinned: list[str]
    duplicates: list[str]
    invalid: list[str]


def is_in_virtualenv() -> bool:
    """Retourne True si Python s'exécute dans un environnement virtuel."""
    return sys.prefix != sys.base_prefix


def audit_requirements(lines: list[str]) -> DependencyReport:
    """Analyse les lignes d'un fichier requirements.txt."""
    seen: set[str] = set()
    pinned: list[str] = []
    unpinned: list[str] = []
    duplicates: list[str] = []
    invalid: list[str] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        match = REQUIREMENT_PATTERN.match(line)
        if not match:
            invalid.append(line)
            continue

        pkg_name = match.group("name").lower().replace("_", "-")
        spec = match.group("spec") or ""

        if pkg_name in seen:
            duplicates.append(line)
        else:
            seen.add(pkg_name)

        if spec.startswith("=="):
            pinned.append(line)
        else:
            unpinned.append(line)

    return DependencyReport(
        pinned=pinned,
        unpinned=unpinned,
        duplicates=duplicates,
        invalid=invalid,
    )


if __name__ == "__main__":
    print("=== Environnement Python actif ===")
    print(f"Version Python : {sys.version.split()[0]}")
    print(f"Dans un venv ? : {is_in_virtualenv()}")
    print()

    sample_requirements = [
        "# Dépendances du projet ML",
        "numpy==1.26.4",
        "scikit-learn==1.5.2",
        "pandas>=2.0.0",
        "matplotlib",
        "numpy==2.0.0",
    ]

    report = audit_requirements(sample_requirements)
    print("=== Audit de requirements.txt ===")
    print(f"Figées (==)   : {report.pinned}")
    print(f"Non figées    : {report.unpinned}")
    print(f"Doublons      : {report.duplicates}")
    print(f"Invalides     : {report.invalid}")
