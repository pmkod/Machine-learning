"""Démonstration de la mutabilité, des références mémoire et des copies en Python."""

import copy


def main() -> None:
    # 1. Aliasing (deux variables pointent vers le même objet en mémoire)
    base_weights = [0.2, 0.5, 0.3]
    alias_weights = base_weights
    alias_weights.append(0.9)

    print("=== 1. Aliasing (même référence) ===")
    print("base_weights  :", base_weights)
    print("alias_weights :", alias_weights)
    print("Même objet (is) ? :", base_weights is alias_weights)

    # 2. Copie superficielle (shallow copy) sur une liste simple vs imbriquée
    config_base = {
        "model": "logistic_regression",
        "hyperparams": [0.01, 100],  # Liste imbriquée (mutable)
    }
    shallow_cfg = config_base.copy()
    shallow_cfg["model"] = "random_forest"       # Ne modifie pas config_base
    shallow_cfg["hyperparams"].append(42)        # Modifie la liste partagée !

    print("\n=== 2. Copie superficielle sur structure imbriquée ===")
    print("config_base :", config_base)
    print("shallow_cfg :", shallow_cfg)
    print(
        "Sous-liste partagée (is) ? :",
        config_base["hyperparams"] is shallow_cfg["hyperparams"],
    )

    # 3. Copie profonde (deep copy) : indépendance totale
    deep_cfg = copy.deepcopy(config_base)
    deep_cfg["hyperparams"].append(999)

    print("\n=== 3. Copie profonde (deepcopy) ===")
    print("config_base :", config_base)
    print("deep_cfg    :", deep_cfg)
    print(
        "Sous-liste partagée (is) ? :",
        config_base["hyperparams"] is deep_cfg["hyperparams"],
    )


if __name__ == "__main__":
    main()
