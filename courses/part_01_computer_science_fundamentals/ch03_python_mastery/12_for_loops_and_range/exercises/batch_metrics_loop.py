"""Parcours de séquences avec for, range(), enumerate() et zip()."""


def compute_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    """Calcule l'exactitude (accuracy) en parcourant deux listes en parallèle avec zip()."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true et y_pred doivent être non vides et de même taille.")

    correct = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        if truth == pred:
            correct += 1
    return correct / len(y_true)


def iter_mini_batches(dataset: list[float], batch_size: int) -> None:
    """Découpe une séquence en mini-lots à l'aide de range(start, stop, step)."""
    print(f"Découpage en mini-lots de taille {batch_size} :")
    for batch_idx, start in enumerate(range(0, len(dataset), batch_size), start=1):
        batch = dataset[start : start + batch_size]
        batch_mean = sum(batch) / len(batch)
        print(f"  Lot {batch_idx} (indices {start}..{start + len(batch) - 1}) : {batch} | moyenne={batch_mean:.2f}")


if __name__ == "__main__":
    y_true = [1, 0, 1, 1, 0, 1]
    y_pred = [1, 0, 0, 1, 0, 1]
    acc = compute_accuracy(y_true, y_pred)
    print(f"Exactitude sur {len(y_true)} exemples : {acc:.2%}\n")

    losses = [0.92, 0.85, 0.78, 0.64, 0.59, 0.52, 0.48]
    iter_mini_batches(losses, batch_size=3)
