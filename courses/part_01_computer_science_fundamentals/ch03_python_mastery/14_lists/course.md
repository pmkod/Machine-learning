# 3.14. Les listes : création, indexation, slicing et méthodes essentielles

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3C : Structures de données
- **Point du sommaire** : `3.14. Les listes : création, indexation, slicing et méthodes essentielles` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imaginez que vous entraînez un modèle de Machine Learning pendant 50 époques et que vous voulez conserver l'historique du score de validation à chaque époque. Créer 50 variables séparées (`score_1`, `score_2`, ..., `score_50`) serait ingérable et empêcherait tout traitement automatique (calcul de la moyenne, recherche du maximum, tri).

Une **liste** (`list`) en Python est une structure de données **ordonnée** et **modifiable** (*mutable*) qui regroupe une séquence d'éléments sous un seul nom de variable. Chaque élément est stocké à une position entière indexée à partir de `0` : on peut accéder directement à un élément par son indice, extraire une sous-séquence par *slicing*, ajouter un élément à la fin ou réorganiser les valeurs en mémoire.

---

## 2. Explication structurée

### Création d'une liste

Une liste s'écrit avec des crochets `[]`, les éléments étant séparés par des virgules. Elle peut contenir n'importe quel type d'objet (même mélangés, bien qu'en pratique on privilégie des listes homogènes).

```python
vide = []                             # ou list()
scores = [0.68, 0.74, 0.79, 0.83]     # liste homogène de flottants
colonnes = ["age", "revenu", "ville"] # liste de chaînes
```

### Indexation positive et négative

Chaque élément possède une position appelée **index** :
- L'**indexation positive** commence à `0` (premier élément) jusqu'à `len(liste) - 1`.
- L'**indexation négative** part de la fin : `-1` désigne le dernier élément, `-2` l'avant-dernier, etc.

```text
Liste        :  [ 0.68 , 0.74 , 0.79 , 0.83 ]
Index +      :      0      1      2      3
Index -      :     -4     -3     -2     -1
```

Accéder à un index hors limites lève une erreur `IndexError`.

### Le découpage (*slicing*) : `liste[debut:fin:pas]`

Le *slicing* extrait une **nouvelle liste** (copie superficielle de la tranche) sans modifier la liste d'origine :
- `debut` : index de départ **inclus** (par défaut `0`).
- `fin` : index d'arrêt **exclu** (par défaut `len(liste)`).
- `pas` : incrément entre deux éléments (par défaut `1` ; un pas négatif parcourt à l'envers).

| Expression | Signification | Exemple sur `[10, 20, 30, 40, 50]` |
| :--- | :--- | :--- |
| `xs[:3]` | 3 premiers éléments | `[10, 20, 30]` |
| `xs[2:]` | À partir de l'index 2 inclus | `[30, 40, 50]` |
| `xs[1:4]` | Index 1 à 3 inclus (4 exclu) | `[20, 30, 40]` |
| `xs[::2]` | Un élément sur deux | `[10, 30, 50]` |
| `xs[::-1]` | Liste inversée (nouvelle copie) | `[50, 40, 30, 20, 10]` |

En ingénierie ML, le *slicing* est omniprésent pour découper une série temporelle (`train = series[:split]`, `test = series[split:]`) ou sélectionner un sous-ensemble de colonnes ou de lots (*batches*).

### Méthodes essentielles et opérations courantes

| Opération / Méthode | Effet | Modifie en place ? | Valeur retournée |
| :--- | :--- | :--- | :--- |
| `xs.append(x)` | Ajoute `x` à la fin | Oui | `None` |
| `xs.extend(iterable)` | Ajoute tous les éléments de `iterable` à la fin | Oui | `None` |
| `xs.insert(i, x)` | Insère `x` à l'index `i` (décale la suite) | Oui | `None` |
| `xs.pop([i])` | Retire l'élément à l'index `i` (par défaut le dernier) | Oui | L'élément retiré |
| `xs.remove(x)` | Retire la **première** occurrence de `x` (`ValueError` si absent) | Oui | `None` |
| `xs.sort(reverse=False)` | Trie la liste sur place | Oui | `None` |
| `sorted(xs, reverse=False)` | Crée une nouvelle liste triée | **Non** | Nouvelle `list` |
| `len(xs)`, `x in xs`, `xs.count(x)` | Taille, test d'appartenance, nombre d'occurrences | Non | `int` / `bool` |

**Point clé de performance** : en interne (CPython), une `list` est un **tableau dynamique** (*dynamic array*). Ajouter ou retirer à la fin (`append`, `pop()`) est très rapide (O(1) amorti), mais insérer ou retirer au début (`insert(0, x)`, `pop(0)`) oblige à décaler tous les éléments suivants (O(n)).

---

## 3. Pratique / Code

Le script exécutable se trouve dans [`exercises/lists_basics.py`](exercises/lists_basics.py).

```python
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
```

Commande d'exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/14_lists/exercises/lists_basics.py"
```

Sortie vérifiée :

```text
Scores initiaux : [0.68, 0.74, 0.79, 0.83, 0.85, 0.84]
Premier score (index 0)   : 0.68
Dernier score (index -1)  : 0.84
Avant-dernier (index -2)  : 0.85
3 premiers scores ([:3])  : [0.68, 0.74, 0.79]
Découpage train / test    : [0.68, 0.74, 0.79, 0.83] / [0.85, 0.84]
Scores inversés ([::-1])  : [0.84, 0.85, 0.83, 0.79, 0.74, 0.68]
Après ajouts et pop()     : [0.6, 0.68, 0.74, 0.79, 0.83, 0.85, 0.84, 0.87, 0.88]
Élément retiré par pop()  : 0.86
Top 3 via sorted()        : [0.88, 0.87, 0.85]
Liste originale intacte   : [0.6, 0.68, 0.74, 0.79, 0.83, 0.85, 0.84, 0.87, 0.88]
Après val_scores.sort()   : [0.6, 0.68, 0.74, 0.79, 0.83, 0.84, 0.85, 0.87, 0.88]
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Écrire `xs = xs.sort()` ou `xs = xs.append(x)`** | Les méthodes de modification en place retournent `None` : vous écrasez votre liste avec `None`. | Appeler `xs.sort()` sans réaffectation, ou utiliser `sorted(xs)` si vous voulez une nouvelle liste. |
| **Confondre `append([a, b])` et `extend([a, b])`** | `append` insère la sous-liste comme un seul élément (`[1, 2, [a, b]]`), alors que `extend` fusionne ses éléments (`[1, 2, a, b]`). | Utiliser `append` pour un élément unique, `extend` pour concaténer une autre séquence. |
| **Modifier une liste pendant qu'on la parcourt (`for x in xs: xs.remove(x)`)** | Les indices se décalent en cours de boucle et certains éléments sont sautés silencieusement. | Construire une nouvelle liste filtrée (ou itérer sur une copie `xs[:]`). |
| **Faire `insert(0, x)` ou `pop(0)` dans une grande boucle** | Chaque opération décale toute la liste en mémoire (coût O(n), donc O(n²) sur une boucle). | Utiliser `append`/`pop()` en fin de liste, ou `collections.deque` si vous avez besoin d'une file FIFO. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence exacte entre `xs.sort()` et `sorted(xs)` ? Dans quel cas choisir l'un plutôt que l'autre ?
2. Sur la liste `data = [10, 20, 30, 40, 50, 60]`, que renvoient `data[1:4]`, `data[-2:]` et `data[::2]` ?
3. Pourquoi `scores.append([0.9, 0.91])` produit-il souvent un bug quand on veut ajouter deux nouveaux scores à la liste ?

### Mini-exercice pratique

En partant de [`exercises/lists_basics.py`](exercises/lists_basics.py), écris une fonction `split_train_val_test(items: list, train_ratio: float = 0.7, val_ratio: float = 0.15)` qui découpe une liste ordonnée en 3 tranches (`train`, `val`, `test`) grâce au *slicing*, sans modifier la liste d'entrée.
- Teste ta fonction sur `list(range(20))` et vérifie que `len(train) + len(val) + len(test) == 20`.

---

## 6. À retenir

- Une **liste (`list`)** est une séquence **ordonnée** et **mutable** (modifiable après création).
- L'indexation commence à `0` et supporte les indices négatifs (`-1` pour le dernier élément).
- Le **slicing** `xs[debut:fin:pas]` exclut toujours la borne `fin` et retourne une nouvelle liste.
- Les méthodes qui modifient en place (`append`, `extend`, `insert`, `remove`, `sort`) retournent `None` (seule `pop` retourne l'élément retiré).
- Préférez `append`/`pop()` en fin de liste pour garder des performances en O(1) amorti.

---

## Références

- Documentation officielle Python — *Data Structures (More on Lists)* : https://docs.python.org/3/tutorial/datastructures.html
- Documentation officielle Python — *Built-in Types: Sequence Types — `list`* : https://docs.python.org/3/library/stdtypes.html#lists
- Python Wiki — *TimeComplexity* : https://wiki.python.org/moin/TimeComplexity
