"""Démonstration des ensembles (set) : dédoublonnage et détection de fuite de données."""


def main() -> None:
    # 1. Dédoublonnage automatique d'une liste d'identifiants
    raw_user_ids = [101, 102, 103, 102, 104, 101, 105]
    unique_user_ids = set(raw_user_ids)
    print("IDs bruts   :", raw_user_ids)
    print("IDs uniques :", sorted(unique_user_ids))

    # 2. Détection de fuite de données (data leakage) entre train et test
    train_ids = {101, 102, 103, 104, 105}
    test_ids = {104, 105, 106, 107}

    leakage = train_ids & test_ids          # Intersection
    all_ids = train_ids | test_ids          # Union
    only_train = train_ids - test_ids       # Différence
    exclusive_ids = train_ids ^ test_ids    # Différence symétrique

    print("\n=== Contrôle d'intégrité train / test ===")
    print("Fuite détectée (train & test)   :", sorted(leakage))
    print("Ensemble total (train | test)   :", sorted(all_ids))
    print("Uniquement train (train - test) :", sorted(only_train))
    print("Exclusifs (train ^ test)        :", sorted(exclusive_ids))
    print("Jeux disjoints ?                :", train_ids.isdisjoint(test_ids))

    # 3. Nettoyage du jeu de test pour supprimer la fuite
    clean_test_ids = test_ids - train_ids
    print("Test nettoyé                    :", sorted(clean_test_ids))
    print("Disjoints après nettoyage ?     :", train_ids.isdisjoint(clean_test_ids))


if __name__ == "__main__":
    main()
