"""Contrôle de boucles (continue, break, for...else) et boucles imbriquées (grid search)."""


def run_early_stopping(val_losses: list[float | None], patience: int = 2) -> None:
    """Simule un entraînement avec lots invalides (continue), early stopping (break) et for...else."""
    best_loss = float("inf")
    epochs_without_improvement = 0

    for epoch, loss in enumerate(val_losses, start=1):
        if loss is None:
            print(f"  Époque {epoch} : métrique manquante -> ignorée (continue)")
            continue

        if loss < best_loss:
            best_loss = loss
            epochs_without_improvement = 0
            print(f"  Époque {epoch} : val_loss={loss:.3f} (nouveau meilleur)")
        else:
            epochs_without_improvement += 1
            print(f"  Époque {epoch} : val_loss={loss:.3f} (sans amélioration : {epochs_without_improvement}/{patience})")

        if epochs_without_improvement >= patience:
            print(f"  -> Early stopping déclenché à l'époque {epoch} (break).")
            break
    else:
        print("  -> Toutes les époques se sont terminées sans early stopping (clause else).")


def grid_search_demo(learning_rates: list[float], batch_sizes: list[int]) -> None:
    """Illustre une recherche par grille (boucles imbriquées) sur 2 hyperparamètres."""
    print("Combinaisons explorées (grid search) :")
    best_config: tuple[float, int] | None = None
    best_score = -1.0

    for lr in learning_rates:
        for bs in batch_sizes:
            # Score synthétique déterministe pour illustrer la sélection
            score = round(1.0 - abs(lr - 0.01) * 10 - abs(bs - 32) * 0.002, 4)
            print(f"  lr={lr:<5} | batch_size={bs:<2} -> score={score:.4f}")
            if score > best_score:
                best_score = score
                best_config = (lr, bs)

    print(f"Meilleure configuration : lr={best_config[0]}, batch_size={best_config[1]} (score={best_score:.4f})")


if __name__ == "__main__":
    print("=== Scénario 1 : Early stopping déclenché ===")
    run_early_stopping([0.80, None, 0.65, 0.67, 0.69, 0.60], patience=2)

    print("\n=== Scénario 2 : Entraînement complet (clause else exécutée) ===")
    run_early_stopping([0.80, 0.72, 0.65], patience=2)

    print("\n=== Scénario 3 : Boucles imbriquées (Grid Search) ===")
    grid_search_demo(learning_rates=[0.001, 0.01, 0.05], batch_sizes=[16, 32])
