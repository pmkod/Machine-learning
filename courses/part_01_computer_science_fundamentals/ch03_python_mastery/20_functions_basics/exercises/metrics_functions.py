"""Démonstration des fonctions : paramètres, arguments, return vs print."""


def compute_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    """Calcule la proportion de prédictions exactes entre y_true et y_pred."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Les listes doivent être non vides et de même longueur.")

    correct = 0
    for truth, pred in zip(y_true, y_pred):
        if truth == pred:
            correct += 1
    return correct / len(y_true)


def log_accuracy_only(y_true: list[int], y_pred: list[int]) -> None:
    """Affiche le score mais ne renvoie rien (retourne implicitement None)."""
    score = compute_accuracy(y_true, y_pred)
    print(f"[LOG] Accuracy affichée : {score:.2%}")


def summarize_predictions(y_true: list[int], y_pred: list[int]) -> tuple[int, int, float]:
    """Retourne un tuple (nb_corrects, total, accuracy)."""
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct, total, correct / total


if __name__ == "__main__":
    labels = [1, 0, 1, 1, 0]
    predictions = [1, 0, 0, 1, 0]

    # 1. Fonction avec return : le résultat est réutilisable dans un calcul
    acc = compute_accuracy(labels, predictions)
    error_rate = 1.0 - acc
    print(f"Accuracy retournée : {acc:.2%} | Taux d'erreur : {error_rate:.2%}")

    # 2. Fonction avec print uniquement : la valeur retournée est None
    result = log_accuracy_only(labels, predictions)
    print(f"Valeur retournée par log_accuracy_only : {result!r}")

    # 3. Retour multiple (tuple unpacking)
    nb_ok, nb_total, score = summarize_predictions(labels, predictions)
    print(f"Bilan : {nb_ok}/{nb_total} prédictions correctes ({score:.2%})")
