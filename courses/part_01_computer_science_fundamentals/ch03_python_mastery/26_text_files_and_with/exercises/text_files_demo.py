"""Lire et écrire des fichiers texte proprement avec `with` et UTF-8."""

from pathlib import Path
import tempfile


def write_training_log(log_path: Path, epochs: list[tuple[int, float]]) -> None:
    """Écrit un journal d'entraînement initial (mode 'w' : écrase si existant)."""
    with open(log_path, mode="w", encoding="utf-8") as file:
        file.write("epoch,loss\n")
        for epoch, loss in epochs:
            file.write(f"{epoch},{loss:.4f}\n")


def append_training_log(log_path: Path, epoch: int, loss: float) -> None:
    """Ajoute une ligne à la fin du journal (mode 'a' : ajout)."""
    with open(log_path, mode="a", encoding="utf-8") as file:
        file.write(f"{epoch},{loss:.4f}\n")


def compute_best_loss_streaming(log_path: Path) -> tuple[int, float]:
    """Lit le fichier ligne par ligne (sans tout charger en mémoire)."""
    best_epoch = -1
    best_loss = float("inf")

    with open(log_path, mode="r", encoding="utf-8") as file:
        header = next(file)  # Ignore la ligne d'en-tête
        _ = header
        for line in file:
            clean_line = line.strip()
            if not clean_line:
                continue
            epoch_str, loss_str = clean_line.split(",")
            epoch = int(epoch_str)
            loss = float(loss_str)
            if loss < best_loss:
                best_epoch = epoch
                best_loss = loss

    print(f"Fichier fermé après le bloc `with` ? {file.closed}")
    return best_epoch, best_loss


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        log_file = Path(tmp_dir) / "training_log.txt"

        write_training_log(log_file, [(1, 0.8542), (2, 0.5120)])
        append_training_log(log_file, epoch=3, loss=0.3895)

        print("Contenu complet du fichier :")
        print(log_file.read_text(encoding="utf-8").strip())

        best_epoch, best_loss = compute_best_loss_streaming(log_file)
        print(f"Meilleure perte : {best_loss:.4f} (époque {best_epoch})")
