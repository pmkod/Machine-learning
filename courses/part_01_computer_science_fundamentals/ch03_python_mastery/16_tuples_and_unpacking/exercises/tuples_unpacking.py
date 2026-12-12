"""Démonstration des tuples et du déballage (unpacking) en Python."""


def summarize_metrics(scores: list[float]) -> tuple[float, float, float]:
    """Retourne (minimum, maximum, moyenne) sous forme de tuple."""
    return min(scores), max(scores), sum(scores) / len(scores)


def main() -> None:
    # 1. Création et tuple à un seul élément (la virgule est indispensable)
    single_value = (42,)
    not_a_tuple = (42)
    print(f"type((42,)) = {type(single_value).__name__}")
    print(f"type((42))  = {type(not_a_tuple).__name__}")

    # 2. Retour multiple de fonction et unpacking classique
    accuracies = [0.72, 0.81, 0.85, 0.79, 0.88]
    low, high, avg = summarize_metrics(accuracies)
    print(f"Min : {low:.2f} | Max : {high:.2f} | Moyenne : {avg:.2f}")

    # 3. Unpacking étendu avec * (capture un nombre variable d'éléments)
    first_epoch, *middle_epochs, last_epoch = accuracies
    print(f"Première : {first_epoch} | Intermédiaires : {middle_epochs} | Dernière : {last_epoch}")

    # 4. Échange de variables sans variable temporaire
    train_ratio, test_ratio = 0.2, 0.8
    train_ratio, test_ratio = test_ratio, train_ratio
    print(f"Après échange -> train_ratio={train_ratio}, test_ratio={test_ratio}")

    # 5. Unpacking dans une boucle for (ex. liste de paires (modèle, score))
    results = [("baseline", 0.71), ("random_forest", 0.86), ("xgboost", 0.89)]
    print("Résultats par modèle :")
    for idx, (model_name, f1_score) in enumerate(results, start=1):
        print(f"  {idx}. {model_name:<15} -> F1 = {f1_score:.2f}")


if __name__ == "__main__":
    main()
