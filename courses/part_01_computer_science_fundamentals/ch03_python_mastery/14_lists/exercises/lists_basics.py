"""Démonstration des listes Python : indexation, slicing et méthodes essentielles."""


def main() -> None:
    # 1. Création d'une liste de scores de validation (accuracy par époque)
    val_scores = [0.68, 0.74, 0.79, 0.83, 0.85, 0.84]
    print("Scores initiaux :", val_scores)

    # 2. Indexation positive et négative
    print(f"Premier score (index 0)   : {val_scores[0]}")
    print(f"Dernier score (index -1)  : {val_scores[-1]}")
    print(f"Avant-dernier (index -2)  : {val_scores[-2]}")

    # 3. Slicing : [début:fin:pas] (fin exclue)
    # Exemple : découper une série de données en train (4 premiers) et test (2 derniers)
    train_part = val_scores[:4]
    test_part = val_scores[4:]
    reversed_scores = val_scores[::-1]
    print("3 premiers scores ([:3])  :", val_scores[:3])
    print("Découpage train / test    :", train_part, "/", test_part)
    print("Scores inversés ([::-1])  :", reversed_scores)

    # 4. Méthodes de modification en place
    val_scores.append(0.87)            # Ajoute un élément à la fin
    val_scores.extend([0.88, 0.86])    # Ajoute plusieurs éléments à la fin
    val_scores.insert(0, 0.60)         # Insère au début (index 0)
    removed_last = val_scores.pop()    # Retire et retourne le dernier élément
    print("Après ajouts et pop()     :", val_scores)
    print("Élément retiré par pop()  :", removed_last)

    # 5. sorted() (nouvelle liste) vs .sort() (en place)
    scores_sorted_copy = sorted(val_scores, reverse=True)
    print("Top 3 via sorted()        :", scores_sorted_copy[:3])
    print("Liste originale intacte   :", val_scores)

    val_scores.sort()  # Modifie la liste en place et retourne None
    print("Après val_scores.sort()   :", val_scores)


if __name__ == "__main__":
    main()
