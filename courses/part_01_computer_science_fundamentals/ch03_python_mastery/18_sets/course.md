# 3.18. Les ensembles (`set`) et opérations ensemblistes (union, intersection, différence)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3C : Structures de données
- **Point du sommaire** : `3.18. Les ensembles (`set`) et opérations ensemblistes (union, intersection, différence)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imaginez que vous venez de séparer vos clients en un jeu d'entraînement (`train_ids`) et un jeu de test (`test_ids`). Avant même d'entraîner un modèle, vous devez vérifier une règle d'or du Machine Learning : **aucun identifiant ne doit apparaître dans les deux jeux à la fois** (sinon il y a fuite de données, *data leakage*).

Avec deux listes, vérifier les éléments communs avec des boucles imbriquées serait lent et verbeux. Un **ensemble (`set`)** modélise directement la notion mathématique d'ensemble : une collection **non ordonnée** d'**éléments uniques**, capable de tester l'appartenance en **O(1)** et d'exprimer en un seul opérateur l'intersection (`train_ids & test_ids`), l'union ou la différence.

---

## 2. Explication structurée

### Création et propriétés fondamentales

```python
vide = set()                        # OBLIGATOIRE : {} crée un dict, pas un set !
classes = {"chat", "chien", "chat"} # Doublons supprimés -> {"chat", "chien"}
uniques = set([10, 20, 10, 30])     # Dédoublonnage depuis une liste
```

Propriétés d'un `set` :
- **Unicité garantie** : un élément ne peut apparaître qu'une seule fois.
- **Non ordonné** : pas d'indexation (`s[0]` lève `TypeError`).
- **Éléments hachables uniquement** : on peut mettre des `int`, `str`, `tuple` immuables dans un `set`, mais pas des `list` ni des `dict`.
- **Mutable** : `s.add(x)`, `s.discard(x)` (ne lève pas d'erreur si absent), `s.remove(x)` (lève `KeyError` si absent).
- **Variante immuable** : `frozenset` (utile si vous avez besoin d'un ensemble comme clé de dictionnaire ou élément d'un autre ensemble).

### Opérations ensemblistes

Soient deux ensembles `A` et `B` :

| Opération | Opérateur | Méthode équivalente | Signification | Exemple ML |
| :--- | :--- | :--- | :--- | :--- |
| **Union** | `A \| B` | `A.union(B)` | Tous les éléments de `A` ou `B` | Vocabulaire total (`train \| test`) |
| **Intersection** | `A & B` | `A.intersection(B)` | Éléments communs à `A` et `B` | Détecter une fuite (`train_ids & test_ids`) |
| **Différence** | `A - B` | `A.difference(B)` | Éléments dans `A` mais pas dans `B` | Mots inconnus en test (`vocab_test - vocab_train`) |
| **Différence symétrique** | `A ^ B` | `A.symmetric_difference(B)` | Éléments dans `A` ou `B`, mais pas les deux | Colonnes divergentes entre deux fichiers CSV |

### Relations entre ensembles (prédicats booléens)

- `A.isdisjoint(B)` : `True` si `A` et `B` n'ont **aucun** élément en commun (idéal pour `assert train_ids.isdisjoint(test_ids)`).
- `A <= B` (`A.issubset(B)`) : `True` si tous les éléments de `A` sont dans `B` (ex. vérifier que toutes les colonnes attendues sont présentes dans un DataFrame).
- `A >= B` (`A.issuperset(B)`) : `True` si `A` contient tous les éléments de `B`.

---

## 3. Pratique / Code

Le script exécutable se trouve dans [`exercises/sets_operations.py`](exercises/sets_operations.py).

```python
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
```

Commande d'exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/18_sets/exercises/sets_operations.py"
```

Sortie vérifiée :

```text
IDs bruts   : [101, 102, 103, 102, 104, 101, 105]
IDs uniques : [101, 102, 103, 104, 105]

=== Contrôle d'intégrité train / test ===
Fuite détectée (train & test)   : [104, 105]
Ensemble total (train | test)   : [101, 102, 103, 104, 105, 106, 107]
Uniquement train (train - test) : [101, 102, 103]
Exclusifs (train ^ test)        : [101, 102, 103, 106, 107]
Jeux disjoints ?                : False
Test nettoyé                    : [106, 107]
Disjoints après nettoyage ?     : True
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Créer un ensemble vide avec `{}`** | `{}` crée un `dict` vide, et appeler `.add()` dessus lève `AttributeError`. | Toujours écrire `set()` pour un ensemble vide. |
| **Compter sur l'ordre d'un `set`** | L'ordre d'itération d'un `set` n'est pas garanti et peut varier entre exécutions (graine de hachage aléatoire `PYTHONHASHSEED`). | Appliquer `sorted(mon_set)` pour un affichage reproductible, ou `dict.fromkeys(xs)` pour dédoublonner en conservant l'ordre. |
| **Confondre `remove(x)` et `discard(x)`** | `remove(x)` lève `KeyError` si `x` n'est pas présent, ce qui peut faire planter un script de nettoyage. | Utiliser `discard(x)` si l'absence est normale, `remove(x)` si l'absence révèle un bug. |
| **Oublier la différence entre opérateurs (`&`, `\|`) et méthodes (`.intersection()`)** | Les opérateurs exigent deux `set`, tandis que les méthodes acceptent n'importe quel itérable (ex. une `list`). | Utiliser les opérateurs entre ensembles déjà constitués pour la lisibilité, ou les méthodes quand le second opérande est une liste/générateur. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi `len({1, 2, 2, 3, 3, 3})` vaut-il `3` et pourquoi `{1, 2}[0]` lève-t-il une erreur ?
2. Comment vérifier en une seule ligne qu'aucun identifiant de `val_ids` n'est présent dans `train_ids` ?
3. En traitement du langage naturel (NLP), quelle opération ensembliste permet de trouver les mots du jeu de test absents du vocabulaire d'entraînement (*Out-Of-Vocabulary*, OOV) ?

### Mini-exercice pratique

En t'inspirant de [`exercises/sets_operations.py`](exercises/sets_operations.py), écris une fonction `check_schema(expected_cols: set[str], actual_cols: set[str]) -> tuple[set[str], set[str]]` qui retourne deux ensembles :
- `missing` : les colonnes attendues mais absentes de `actual_cols` ;
- `unexpected` : les colonnes présentes dans `actual_cols` mais non attendues.
Teste-la avec `expected_cols = {"id", "age", "income", "target"}` et `actual_cols = {"id", "age", "city", "target"}`.

---

## 6. À retenir

- Un **ensemble (`set`)** stocke des **éléments uniques et hachables**, sans ordre garanti.
- Un ensemble vide s'écrit toujours `set()` (jamais `{}`).
- Le test d'appartenance `x in s` s'effectue en **O(1)** en moyenne grâce au hachage.
- Les opérations ensemblistes (`|`, `&`, `-`, `^`, `.isdisjoint()`, `<=`) rendent le contrôle de qualité des données (dédoublonnage, détection de *data leakage*, validation de schémas) concis et rapide.
- Pour un ensemble immuable (utilisable comme clé de `dict`), utilisez `frozenset`.

---

## Références

- Documentation officielle Python — *Data Structures: Sets* : https://docs.python.org/3/tutorial/datastructures.html#sets
- Documentation officielle Python — *Built-in Types: Set Types — `set`, `frozenset`* : https://docs.python.org/3/library/stdtypes.html#set-types-set-frozenset
- Python Wiki — *TimeComplexity* : https://wiki.python.org/moin/TimeComplexity
