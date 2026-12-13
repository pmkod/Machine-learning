# 3.15. Mutabilité, références en mémoire et copie (copie superficielle vs copie profonde)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3C : Structures de données
- **Point du sommaire** : `3.15. Mutabilité, références en mémoire et copie (copie superficielle vs copie profonde)` (`sources/table_of_contents.md`)

---

## 1. Intuition

En Python, écrire `b = a` **ne crée pas une copie** de l'objet `a`. Une variable n'est pas un emplacement qui duplique une valeur, mais une **référence** (un nom dans un espace de noms) qui pointe vers l'adresse mémoire d'un objet. Lorsque vous exécutez `b = a`, les deux variables `a` et `b` référencent le **même** objet en mémoire (`id(a) == id(b)`).

Si cet objet est **immuable** (comme un entier `int` ou une chaîne `str`), cela ne pose aucun souci : toute modification crée un nouvel objet ailleurs en mémoire. En revanche, si l'objet est **mutable** (comme une `list` ou un `dict`), modifier l'objet via `b` modifie aussi ce que voit `a`. En Machine Learning, ce mécanisme est responsable de bugs subtils redoutables : corrompre les données d'entraînement en pensant modifier une copie, ou contaminer une configuration d'expérience d'un essai à l'autre.

---

## 2. Explication structurée

### Objets mutables vs objets immuables

En Python, **tout est objet**, et chaque objet possède trois propriétés :
1. Une **identité** (`id(obj)`), unique pendant la durée de vie de l'objet (en CPython, son adresse mémoire).
2. Un **type** (`type(obj)`).
3. Une **valeur** (modifiable ou non).

| Catégorie | Types courants | Comportement lors d'une « modification » |
| :--- | :--- | :--- |
| **Immuables** (*immutable*) | `int`, `float`, `bool`, `str`, `tuple`, `frozenset`, `bytes` | Impossible de modifier en place : une nouvelle instance est créée en mémoire. |
| **Mutables** (*mutable*) | `list`, `dict`, `set`, objets personnalisés (par défaut) | L'objet peut être modifié en place tout en conservant le même `id()`. |

### Égalité de valeur (`==`) vs identité d'objet (`is`)

- `a == b` vérifie si les deux objets ont la **même valeur**.
- `a is b` vérifie si `a` et `b` pointent vers le **même objet en mémoire** (`id(a) == id(b)`).

### Aliasing, copie superficielle et copie profonde

Imaginons un dictionnaire contenant une liste imbriquée : `cfg = {"lr": 0.01, "layers": [64, 32]}`.

```text
1) Aliasing : alias = cfg
   cfg   ──┐
           ▼
   alias ──▶ { "lr": 0.01, "layers": ──▶ [64, 32] }   (tout est partagé)

2) Copie superficielle : shallow = cfg.copy()   (ou copy.copy(cfg))
   cfg     ──▶ { "lr": 0.01, "layers": ──┐
                                         ▼
                                      [64, 32]        (la sous-liste reste partagée !)
                                         ▲
   shallow ──▶ { "lr": 0.01, "layers": ──┘

3) Copie profonde : deep = copy.deepcopy(cfg)
   cfg  ──▶ { "lr": 0.01, "layers": ──▶ [64, 32] }
   deep ──▶ { "lr": 0.01, "layers": ──▶ [64, 32] }    (duplication récursive complète)
```

| Méthode | Comment l'écrire | Niveau de duplication | Coût |
| :--- | :--- | :--- | :--- |
| **Affectation (aliasing)** | `b = a` | Aucune copie (même référence) | O(1) |
| **Copie superficielle** (*shallow copy*) | `a.copy()`, `a[:]`, `list(a)`, `copy.copy(a)` | Duplique uniquement le conteneur de niveau 1 ; les objets imbriqués restent partagés | O(n) |
| **Copie profonde** (*deep copy*) | `copy.deepcopy(a)` | Duplique récursivement le conteneur et tous les objets imbriqués | Plus lent et plus gourmand en RAM |

**Règle d'ingénierie** :
- Si votre liste contient uniquement des types immuables (`[0.1, 0.2, 0.3]`), une **copie superficielle** (`xs.copy()`) suffit amplement et est rapide.
- Dès que vous manipulez des structures **imbriquées mutables** (liste de listes, dictionnaire de configurations contenant des listes/sous-dictionnaires), utilisez `copy.deepcopy()` pour garantir l'isolation complète.

---

## 3. Pratique / Code

Le script exécutable se trouve dans [`exercises/mutability_and_copy.py`](exercises/mutability_and_copy.py).

```python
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
```

Commande d'exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/15_mutability_and_copy/exercises/mutability_and_copy.py"
```

Sortie vérifiée :

```text
=== 1. Aliasing (même référence) ===
base_weights  : [0.2, 0.5, 0.3, 0.9]
alias_weights : [0.2, 0.5, 0.3, 0.9]
Même objet (is) ? : True

=== 2. Copie superficielle sur structure imbriquée ===
config_base : {'model': 'logistic_regression', 'hyperparams': [0.01, 100, 42]}
shallow_cfg : {'model': 'random_forest', 'hyperparams': [0.01, 100, 42]}
Sous-liste partagée (is) ? : True

=== 3. Copie profonde (deepcopy) ===
config_base : {'model': 'logistic_regression', 'hyperparams': [0.01, 100, 42]}
deep_cfg    : {'model': 'logistic_regression', 'hyperparams': [0.01, 100, 42, 999]}
Sous-liste partagée (is) ? : False
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Initialiser une matrice avec `[[0] * 3] * 3`** | Les 3 lignes sont des **alias de la même sous-liste** : modifier `m[0][0] = 1` modifie toute la première colonne. | Utiliser une compréhension : `[[0] * 3 for _ in range(3)]`. |
| **Modifier un argument mutable dans une fonction par effet de bord** | L'appelant ne s'attend pas forcément à ce que sa liste ou son dictionnaire soit altéré en silence. | Documenter clairement toute mutation en place, ou travailler sur une copie (`data = data.copy()`). |
| **Utiliser une liste vide comme valeur par défaut (`def f(x, acc=[])`)** | En Python, les valeurs par défaut sont évaluées **une seule fois** à la définition de la fonction : la liste est partagée entre tous les appels ! | Toujours utiliser `None` : `def f(x, acc=None): acc = [] if acc is None else acc`. |
| **Utiliser `copy.deepcopy()` partout « par sécurité »** | Sur de gros jeux de données, `deepcopy` peut exploser le temps CPU et la consommation RAM. | Réserver `deepcopy` aux objets de configuration ou structures imbriquées de taille raisonnable ; privilégier l'immuabilité quand c'est possible. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre `a == b` et `a is b` ? Deux listes différentes peuvent-elles satisfaire `a == b` tout en ayant `a is b == False` ?
2. Pourquoi `shallow_cfg["model"] = "random_forest"` n'a-t-il pas modifié `config_base`, alors que `shallow_cfg["hyperparams"].append(42)` l'a modifié ?
3. Que se passe-t-il si l'on exécute `grid = [[0] * 2] * 3; grid[0][0] = 9` ? Explique pourquoi.

### Mini-exercice pratique

Crée une fonction `clone_and_update_matrix(matrix: list[list[int]], row: int, col: int, value: int) -> list[list[int]]` qui retourne une **nouvelle** matrice avec la case `(row, col)` mise à jour, sans jamais modifier la matrice d'origine.
- Vérifie avec `assert` que la matrice originale reste inchangée après l'appel, et compare le comportement si tu utilises `matrix.copy()` au lieu de `copy.deepcopy(matrix)`.

---

## 6. À retenir

- En Python, les variables sont des **références** vers des objets en mémoire ; `b = a` crée un **alias**, pas une copie.
- Les types **immuables** (`int`, `str`, `tuple`, etc.) ne peuvent pas être modifiés en place ; les types **mutables** (`list`, `dict`, `set`) le peuvent.
- `==` teste l'égalité des **valeurs** ; `is` teste l'identité en **mémoire** (`id()`).
- Une **copie superficielle** (`.copy()`, `[:]`) duplique uniquement le premier niveau ; une **copie profonde** (`copy.deepcopy`) duplique récursivement tous les niveaux imbriqués.
- Ne jamais utiliser un objet mutable comme valeur par défaut d'un paramètre de fonction ni multiplier une liste de listes (`[[0] * n] * m`).

---

## Références

- Documentation officielle Python — *Data model (Objects, values and types)* : https://docs.python.org/3/reference/datamodel.html
- Documentation officielle Python — *`copy` — Shallow and deep copy operations* : https://docs.python.org/3/library/copy.html
- Luciano Ramalho, *Fluent Python* (2e éd., O'Reilly) — Chapitre 6 (« Object References, Mutability, and Recycling »).
