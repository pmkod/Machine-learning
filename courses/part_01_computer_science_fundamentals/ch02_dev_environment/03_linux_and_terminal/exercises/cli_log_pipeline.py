"""Petit outil CLI dans l'esprit Unix : stdin, stdout, stderr, flags et codes de retour.

Permet de filtrer des lignes de logs d'entraînement ML selon une précision minimale.
Utilise uniquement la bibliothèque standard Python 3.
"""

import argparse
import sys

SAMPLE_LOGS = [
    "epoch=1 loss=0.820 acc=0.680",
    "epoch=2 loss=0.540 acc=0.790",
    "epoch=3 loss=0.390 acc=0.855",
    "epoch=4 loss=0.310 acc=0.892",
    "ligne_corrompue_sans_metriques",
    "epoch=5 loss=0.260 acc=0.915",
]


def parse_log_line(line: str) -> dict[str, float] | None:
    """Extrait les paires clé=valeur numériques d'une ligne de log."""
    metrics: dict[str, float] = {}
    for token in line.strip().split():
        if "=" not in token:
            return None
        key, value = token.split("=", maxsplit=1)
        try:
            metrics[key] = float(value)
        except ValueError:
            return None
    return metrics if "acc" in metrics else None


def filter_logs(lines: list[str], min_acc: float) -> tuple[list[str], int]:
    """Filtre les lignes valides avec acc >= min_acc et compte les lignes ignorées."""
    kept: list[str] = []
    invalid_count = 0

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        parsed = parse_log_line(stripped)
        if parsed is None:
            invalid_count += 1
            print(f"[AVERTISSEMENT] Ligne ignorée : {stripped}", file=sys.stderr)
            continue
        if parsed["acc"] >= min_acc:
            kept.append(stripped)

    return kept, invalid_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Filtre des logs d'entraînement ML selon un seuil d'accuracy."
    )
    parser.add_argument(
        "--min-acc",
        type=float,
        default=0.85,
        help="Précision minimale pour conserver une ligne (défaut : 0.85).",
    )
    parser.add_argument(
        "--from-stdin",
        action="store_true",
        help="Lire les logs depuis l'entrée standard (stdin) au lieu de l'exemple intégré.",
    )
    args = parser.parse_args()

    if not 0.0 <= args.min_acc <= 1.0:
        print("Erreur : --min-acc doit être compris entre 0.0 et 1.0.", file=sys.stderr)
        return 2

    lines = sys.stdin.read().splitlines() if args.from_stdin else SAMPLE_LOGS
    kept, invalid_count = filter_logs(lines, min_acc=args.min_acc)

    for line in kept:
        print(line)

    print(
        f"[INFO] {len(kept)} ligne(s) retenue(s) (acc >= {args.min_acc:.2f}), "
        f"{invalid_count} ligne(s) invalide(s).",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
