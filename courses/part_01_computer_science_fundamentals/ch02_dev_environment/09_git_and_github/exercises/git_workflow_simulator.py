"""Simulation minimale du modèle de données Git (staging, commits, branches, HEAD).

Illustre concrètement comment Git stocke des instantanés immuables identifiés
par un hash cryptographique (SHA-1 raccourci) et comment les branches ne sont
que de simples pointeurs mobiles vers un commit.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Commit:
    """Représente un commit Git immuable."""

    commit_id: str
    message: str
    parent: str | None
    snapshot: dict[str, str]


class MiniGitRepo:
    """Mini dépôt Git en mémoire pour comprendre les 3 zones et les branches."""

    def __init__(self) -> None:
        self.working_dir: dict[str, str] = {}
        self.staging_area: dict[str, str] = {}
        self.commits: dict[str, Commit] = {}
        self.branches: dict[str, str | None] = {"main": None}
        self.head: str = "main"

    def write_file(self, filename: str, content: str) -> None:
        """Modifie ou crée un fichier dans le répertoire de travail."""
        self.working_dir[filename] = content

    def add(self, filename: str) -> None:
        """Ajoute un fichier du répertoire de travail à la zone de staging."""
        if filename not in self.working_dir:
            raise FileNotFoundError(f"Fichier introuvable : {filename}")
        self.staging_area[filename] = self.working_dir[filename]

    def commit(self, message: str) -> Commit:
        """Enregistre un nouvel instantané immuable sur la branche courante."""
        if not self.staging_area:
            raise ValueError("Rien dans la zone de staging : utilisez add() avant commit().")

        parent_id = self.branches[self.head]
        base_snapshot = dict(self.commits[parent_id].snapshot) if parent_id else {}
        base_snapshot.update(self.staging_area)

        payload = json.dumps(
            {"parent": parent_id, "message": message, "snapshot": base_snapshot},
            sort_keys=True,
        ).encode("utf-8")
        commit_id = hashlib.sha1(payload).hexdigest()[:7]

        new_commit = Commit(
            commit_id=commit_id,
            message=message,
            parent=parent_id,
            snapshot=base_snapshot,
        )
        self.commits[commit_id] = new_commit
        self.branches[self.head] = commit_id
        self.staging_area.clear()
        return new_commit

    def switch_new_branch(self, branch_name: str) -> None:
        """Crée une branche pointant sur le commit courant et bascule dessus."""
        if branch_name in self.branches:
            raise ValueError(f"La branche '{branch_name}' existe déjà.")
        self.branches[branch_name] = self.branches[self.head]
        self.head = branch_name

    def log(self) -> list[str]:
        """Retourne l'historique linéaire depuis HEAD jusqu'au commit initial."""
        history: list[str] = []
        current_id = self.branches[self.head]
        while current_id is not None:
            c = self.commits[current_id]
            history.append(f"{c.commit_id} - {c.message} (fichiers: {sorted(c.snapshot)})")
            current_id = c.parent
        return history


if __name__ == "__main__":
    repo = MiniGitRepo()

    # 1. Commit initial sur main
    repo.write_file("train.py", "lr = 0.01\n")
    repo.write_file(".gitignore", ".venv/\ndata/\n")
    repo.add("train.py")
    repo.add(".gitignore")
    repo.commit("Initial commit: baseline training script")

    # 2. Création d'une branche dédiée pour une expérience
    repo.switch_new_branch("feat/tune-lr")
    repo.write_file("train.py", "lr = 0.003\n")
    repo.add("train.py")
    repo.commit("Tune learning rate to 0.003")

    print(f"Branche active (HEAD) : {repo.head}")
    print(f"Pointeurs de branches : {repo.branches}")
    print("Historique (git log)  :")
    for entry in repo.log():
        print(f"  * {entry}")
