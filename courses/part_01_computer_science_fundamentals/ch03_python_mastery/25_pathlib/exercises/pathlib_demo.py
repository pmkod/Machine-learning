"""Démonstration de pathlib pour organiser et inspecter un projet ML."""

from pathlib import Path
import tempfile


def setup_mock_ml_project(root: Path) -> None:
    """Crée une arborescence minimale de projet ML dans `root`."""
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    models_dir = root / "models" / "exp_01"

    # Crée les dossiers intermédiaires sans erreur s'ils existent déjà
    for directory in (raw_dir, processed_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Crée quelques fichiers d'exemple
    (raw_dir / "train.csv").write_text("x,y\n1.0,2.0\n", encoding="utf-8")
    (raw_dir / "test.csv").write_text("x,y\n3.0,6.0\n", encoding="utf-8")
    (processed_dir / "features.csv").write_text("x_scaled,y\n0.5,2.0\n", encoding="utf-8")
    (models_dir / "metrics.json").write_text('{"rmse": 0.42}\n', encoding="utf-8")


def inspect_path(file_path: Path, project_root: Path) -> None:
    """Affiche les principales propriétés d'un objet Path."""
    rel = file_path.relative_to(project_root)
    print(f"Chemin relatif : {rel.as_posix()}")
    print(f"  - name   : {file_path.name}")
    print(f"  - stem   : {file_path.stem}")
    print(f"  - suffix : {file_path.suffix}")
    print(f"  - parent : {file_path.parent.name}")
    print(f"  - exists : {file_path.exists()} | is_file : {file_path.is_file()}")


if __name__ == "__main__":
    # Utilisation d'un dossier temporaire pour ne laisser aucun fichier résiduel
    with tempfile.TemporaryDirectory() as tmp_dir:
        project_root = Path(tmp_dir)
        setup_mock_ml_project(project_root)

        train_file = project_root / "data" / "raw" / "train.csv"
        inspect_path(train_file, project_root)

        # Changer l'extension d'un chemin sans modifier le fichier sur disque
        parquet_target = train_file.with_suffix(".parquet")
        print(f"Cible convertie : {parquet_target.relative_to(project_root).as_posix()}")

        # Recherche récursive de tous les fichiers CSV dans le projet
        csv_files = sorted(project_root.rglob("*.csv"))
        print(f"\nFichiers CSV trouvés ({len(csv_files)}) :")
        for path in csv_files:
            print(f"  - {path.relative_to(project_root).as_posix()}")
