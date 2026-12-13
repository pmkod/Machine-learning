# 4.9. Récursivité

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.9. Récursivité` (`sources/table_of_contents.md`)

---

## 1. Intuition

Prenons un problème informatique courant : compter le nombre total de fichiers contenus dans un dossier qui contient lui-même des sous-dossiers, imbriqués sur une profondeur inconnue à l'avance. Pour résoudre ce problème, on compte les fichiers directement présents dans le dossier courant, puis on applique exactement la même fonction à chaque sous-dossier, jusqu'à atteindre un dossier qui ne contient plus aucun sous-dossier.

En programmation, la **récursivité** consiste pour une fonction à **s'appeler elle-même sur un sous-problème strictement plus petit**, jusqu'à atteindre un cas trivial appelé **cas de base**. C'est la façon la plus naturelle d'exprimer des algorithmes sur des structures hiérarchiques : dossiers d'un disque, fichiers JSON/YAML imbriqués, arbres de décision, graphes de calcul ou algorithmes « diviser pour régner » (comme le tri fusion vu en `4.8`).

---

## 2. Explication structurée

### Anatomie d'une fonction récursive

Toute fonction récursive correcte repose sur **deux piliers indispensables** :
1. **Le cas de base (*base case*)** : la condition d'arrêt qui retourne directement un résultat sans nouvel appel récursif. Sans lui, la fonction s'appelle indéfiniment jusqu'au débordement de pile (*stack overflow*).
2. **Le cas récursif (*recursive case*)** : l'appel à la fonction sur une entrée **strictement plus petite** qui converge vers le cas de base.

### Ce qui se passe en mémoire : la pile d'appels (*call stack*)

Chaque appel de fonction crée un cadre d'exécution (*stack frame*) contenant ses variables locales et l'adresse de retour. Les appels s'empilent en ordre **LIFO** (*Last In, First Out*) puis se dépilent lorsque le cas de base est atteint :

```text
fact(3)
 └─ attend 3 * fact(2)
      └─ attend 2 * fact(1)
           └─ retourne 1          (cas de base)
      └─ retourne 2 * 1 = 2
 └─ retourne 3 * 2 = 6
```

- **Coût mémoire caché** : une récursion de profondeur `d` consomme au minimum `O(d)` de mémoire sur la pile d'appels.
- **Spécificité Python** : CPython fixe une limite de profondeur (`sys.getrecursionlimit()`, généralement `1000`) et lève `RecursionError` au-delà. De plus, **Python n'implémente pas l'optimisation de la récursion terminale (*Tail Call Optimization*, TCO)** : une récursion linéaire sur `n = 10 000` plantera toujours en Python.

### Récursion linéaire vs arbre d'appels exponentiel

- **Récursion linéaire** (1 appel récursif par étape, ex. `fact(n)` ou descente dans un arbre de décision) : complexité `O(n)` ou `O(hauteur)`.
- **Récursion arborescente sans cache** (2 appels qui se chevauchent, ex. `fib(n) = fib(n-1) + fib(n-2)`) : le nombre d'appels explose en `O(2^n)` car les mêmes valeurs sont recalculées des milliers de fois. C'est précisément ce défaut que la **programmation dynamique** (`4.10`) résout.

### Récursivité vs itération : comment choisir ?

| Critère | Récursivité | Itération (boucle / pile explicite) |
| :--- | :--- | :--- |
| **Lisibilité** | Très naturelle sur arbres, graphes, JSON imbriqués, diviser pour régner | Plus directe sur les séquences plates (listes, tableaux) |
| **Mémoire** | `O(profondeur)` sur la pile d'appels | `O(1)` (boucle simple) ou `O(profondeur)` sur le tas (pile explicite) |
| **Risque en Python** | `RecursionError` si profondeur > ~1000 | Aucune limite artificielle de pile |
| **Exemples ML** | Inférence/construction d'un arbre de décision (CART), parsing de configs YAML | Boucles d'entraînement (*epochs*), descente de gradient |

---

## 3. Pratique / Code

Le script [`exercises/recursion_demo.py`](exercises/recursion_demo.py) illustre deux usages réels et propres de la récursivité en ingénierie ML (aplatissement de configuration imbriquée et prédiction dans un arbre de décision), puis met en évidence l'explosion combinatoire de Fibonacci naïf face à sa version itérative.

```python
from typing import Any


def predict_tree(node: dict[str, Any], sample: dict[str, float]) -> str:
    """Évalue récursivement un échantillon dans un arbre de décision."""
    # Cas de base : nœud feuille
    if "prediction" in node:
        return str(node["prediction"])

    # Cas récursif : descendre dans la branche gauche ou droite
    feature = node["feature"]
    threshold = node["threshold"]
    if sample[feature] <= threshold:
        return predict_tree(node["left"], sample)
    return predict_tree(node["right"], sample)
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/09_recursion/exercises/recursion_demo.py"
```

Sortie réelle vérifiée :

```text
Limite de récursion Python par défaut : 1000

=== Aplatissement récursif de configuration ===
  model.type = random_forest
  model.params.n_estimators = 200
  model.params.max_depth = 12
  training.seed = 42
  training.cv_folds = 5

=== Inférence récursive sur arbre de décision ===
Client {'income': 4200.0, 'debt_ratio': 0.28} -> prédiction : risque_faible

=== Fibonacci(n=20) ===
Récursif naïf : résultat=6765, nombre d'appels=21891
Itératif      : résultat=6765, itérations=19
```

**Ce que cet exemple montre :**
- Pour un arbre de décision ou un dictionnaire imbriqué, la profondeur est faible (quelques niveaux) et le code récursif tient en une dizaine de lignes limpides.
- Pour `Fibonacci(20)`, la version récursive naïve effectue **21 891 appels** contre **19 itérations** pour la version itérative : la récursivité mal maîtrisée peut détruire les performances.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier le cas de base ou ne pas converger vers lui** | Provoque une récursion infinie et un crash `RecursionError`. | Toujours écrire et vérifier le cas de base en premier, et prouver que la taille du problème décroît strictement. |
| **Augmenter `sys.setrecursionlimit()` pour « réparer » un algorithme** | Risque de provoquer une *segmentation fault* (débordement réel de la pile C) plutôt qu'une exception Python propre. | Si la profondeur peut dépasser quelques centaines, réécrire en itératif avec une pile explicite (`list`). |
| **Recalculer les mêmes sous-problèmes (type Fibonacci naïf)** | Complexité exponentielle `O(2^n)` inutilisable dès `n = 40`. | Identifier les sous-problèmes qui se chevauchent et appliquer la mémoïsation ou la programmation dynamique (`4.10`). |
| **Copier des tranches de listes (`arr[1:]`) à chaque appel** | Chaque tranche coûte `O(n)` en temps et mémoire, transformant un `O(n)` en `O(n^2)`. | Passer des indices `(arr, start, end)` au lieu de découper la liste à chaque appel récursif. |

---

## 5. Vérification

### Questions de compréhension

1. Quels sont les deux éléments obligatoires pour garantir qu'une fonction récursive se termine ?
2. Pourquoi la récursion terminale (*tail recursion*) ne protège-t-elle pas contre `RecursionError` en Python ?
3. Si tu dois parcourir un arbre de décision de profondeur maximale 15, la récursivité est-elle un bon choix ? Et si tu dois parcourir une liste chaînée de 50 000 éléments ?

### Mini-exercice pratique

Dans [`exercises/recursion_demo.py`](exercises/recursion_demo.py), ajoute une fonction récursive `tree_depth(node: dict[str, Any]) -> int` qui calcule la profondeur maximale d'un arbre de décision (un nœud feuille a une profondeur de `0`).
- Vérifie que `tree_depth(decision_tree)` retourne bien `2`, et qu'une feuille seule retourne `0`.

---

## 6. À retenir

- Une fonction **récursive** résout un problème en s'appelant sur un sous-problème plus petit jusqu'à un **cas de base**.
- Chaque appel consomme un cadre sur la **pile d'appels** (`O(profondeur)` en mémoire).
- En Python, la profondeur est limitée (~1000 par défaut) et il n'y a pas d'optimisation de la récursion terminale.
- La récursivité brille sur les structures **arborescentes** (arbres de décision, JSON, diviser pour régner) à profondeur maîtrisée.
- Dès que des sous-problèmes récursifs se répètent, passe à la **programmation dynamique** (`4.10`) ou à l'itération.

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Chapitre 4 (« Divide-and-Conquer »).
- Documentation officielle Python 3 — Module [`sys.getrecursionlimit`](https://docs.python.org/3/library/sys.html#sys.getrecursionlimit).
- Allen B. Downey, *Think Python* (2e éd.) — Chapitres 5 et 6 (récursivité et diagrammes de pile).
