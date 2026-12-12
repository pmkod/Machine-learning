"""Démonstration des 3 projets intermédiaires (point 3.41).

Utilise uniquement la bibliothèque standard Python 3 (csv, json, pathlib,
dataclasses, tempfile) dans un dossier temporaire pour ne laisser aucun
fichier résiduel dans le dépôt.
"""

from __future__ import annotations

import csv
import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path


# --- Projet 1 : Analyseur de fichiers CSV -> rapport JSON ---


def analyze_experiments_csv(csv_path: Path, report_json_path: Path) -> dict[str, object]:
    """Lit un CSV d'expériences ML et exporte un résumé statistique en JSON."""
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        raise ValueError("Le fichier CSV est vide.")

    f1_scores = [float(r["f1_score"]) for r in rows]
    best_row = max(rows, key=lambda r: float(r["f1_score"]))

    report: dict[str, object] = {
        "total_runs": len(rows),
        "mean_f1": round(sum(f1_scores) / len(f1_scores), 4),
        "best_model": best_row["model"],
        "best_f1": float(best_row["f1_score"]),
    }

    report_json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


# --- Projet 2 : Carnet de contacts en POO avec persistance JSON ---


@dataclass
class Contact:
    """Modélise un contact avec nom, e-mail et rôle."""

    name: str
    email: str
    role: str


class ContactBook:
    """Carnet de contacts orienté objet avec recherche et sauvegarde JSON."""

    def __init__(self) -> None:
        self._contacts: dict[str, Contact] = {}

    def add(self, contact: Contact) -> None:
        key = contact.email.lower().strip()
        if "@" not in key:
            raise ValueError(f"E-mail invalide : {contact.email}")
        self._contacts[key] = contact

    def search(self, query: str) -> list[Contact]:
        q = query.lower().strip()
        return [
            c
            for c in self._contacts.values()
            if q in c.name.lower() or q in c.role.lower()
        ]

    def save_json(self, path: Path) -> None:
        payload = [asdict(c) for c in self._contacts.values()]
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: Path) -> ContactBook:
        book = cls()
        raw_items = json.loads(path.read_text(encoding="utf-8"))
        for item in raw_items:
            book.add(Contact(**item))
        return book


# --- Projet 3 : Script d'automatisation (classement de fichiers) ---

EXTENSION_CATEGORIES: dict[str, str] = {
    ".csv": "datasets",
    ".json": "datasets",
    ".log": "logs",
    ".txt": "logs",
    ".py": "scripts",
}


def organize_directory(source_dir: Path, dry_run: bool = False) -> dict[str, list[str]]:
    """Classe les fichiers d'un dossier par catégorie d'extension."""
    summary: dict[str, list[str]] = {}
    for item in sorted(source_dir.iterdir()):
        if not item.is_file():
            continue
        category = EXTENSION_CATEGORIES.get(item.suffix.lower(), "other")
        summary.setdefault(category, []).append(item.name)

        if not dry_run:
            target_dir = source_dir / category
            target_dir.mkdir(exist_ok=True)
            item.rename(target_dir / item.name)
    return summary


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)

        # 1. Analyseur CSV -> JSON
        csv_file = workspace / "experiments.csv"
        csv_file.write_text(
            "run_id,model,f1_score\n"
            "1,logistic_regression,0.81\n"
            "2,random_forest,0.87\n"
            "3,gradient_boosting,0.91\n",
            encoding="utf-8",
        )
        report_file = workspace / "report.json"
        report = analyze_experiments_csv(csv_file, report_file)
        print("=== 1. Analyseur CSV -> JSON ===")
        print(json.dumps(report, ensure_ascii=False))

        # 2. Carnet de contacts POO
        book = ContactBook()
        book.add(Contact("Alice Martin", "alice@ml-lab.org", "ML Engineer"))
        book.add(Contact("Karim Benali", "karim@ml-lab.org", "Data Scientist"))
        contacts_file = workspace / "contacts.json"
        book.save_json(contacts_file)
        reloaded = ContactBook.load_json(contacts_file)
        matches = reloaded.search("ml")
        print("\n=== 2. Carnet de contacts POO ===")
        print(f"Contacts rechargés correspondant à 'ml' : {[c.name for c in matches]}")

        # 3. Script d'automatisation
        inbox = workspace / "inbox"
        inbox.mkdir()
        for filename in ["train.csv", "metrics.json", "run.log", "train.py", "notes.md"]:
            (inbox / filename).write_text("contenu exemple\n", encoding="utf-8")

        plan = organize_directory(inbox, dry_run=False)
        print("\n=== 3. Script d'automatisation ===")
        for category, files in sorted(plan.items()):
            print(f"{category}/ -> {files}")


if __name__ == "__main__":
    main()
