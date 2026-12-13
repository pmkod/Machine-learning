# 4.1. Introduction à l'algorithmique

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.1. Introduction à l'algorithmique` (`sources/table_of_contents.md`)

---

## 1. Intuition

Supposons que vous cherchiez un identifiant précis dans un tableau trié de 50 000 identifiants utilisateurs stockés en mémoire.

- **Stratégie A (recherche linéaire)** : parcourir le tableau séquentiellement à partir de l'indice `0`, élément par élément, jusqu'à trouver la valeur cible. Si l'identifiant se trouve en fin de tableau ou est absent, le programme effectue 50 000 comparaisons.
- **Stratégie B (recherche dichotomique)** : lire l'élément situé au milieu du tableau. Si la cible est supérieure, la première moitié des indices est écartée et l'opération est répétée sur la seconde moitié. En 16 comparaisons maximum ($\lceil \log_2(50\,000) \rceil$), l'identifiant est localisé ou son absence est prouvée.

Ces deux stratégies résolvent exactement le même problème, mais pas du tout à la même vitesse. Un **algorithme**, c'est précisément cette **procédure étape par étape, claire et finie**, qui transforme une **entrée** (des données) en une **sortie** (un résultat).

En Machine Learning, l'algorithmique est partout : entraîner un modèle consiste à exécuter un algorithme d'optimisation (comme la descente de gradient), prétraiter des millions de lignes repose sur des algorithmes de tri, de filtrage et d'indexation, et servir des prédictions en temps réel impose des choix algorithmiques rigoureux.

---

## 2. Explication structurée

### Définition et propriétés d'un bon algorithme

Dans l'ouvrage de référence *Introduction to Algorithms* (Cormen, Leiserson, Rivest & Stein — souvent appelé **CLRS**), un algorithme est défini comme toute procédure de calcul bien définie qui prend une ou plusieurs valeurs en entrée et produit une ou plusieurs valeurs en sortie.

Un algorithme utilisable en ingénierie doit respecter cinq propriétés essentielles :

| Propriété | Signification concrète | Question à se poser |
| :--- | :--- | :--- |
| **Entrées et sorties définies** | Le contrat (types, formats, préconditions) est explicite. | *Quelles données sont attendues ? La liste doit-elle être triée ?* |
| **Précision (non-ambiguïté)** | Chaque étape est décrite sans place à l'interprétation. | *Un programme peut-il exécuter chaque instruction exactement ?* |
| **Terminaison** | L'algorithme s'arrête toujours après un nombre fini d'étapes. | *Existe-t-il un cas limite qui provoque une boucle infinie ?* |
| **Correction (*correctness*)** | Pour toute entrée valide, la sortie respecte la spécification. | *L'algorithme fonctionne-t-il aussi sur une liste vide ou un élément absent ?* |
| **Efficacité** | Il consomme un temps et une mémoire raisonnables lorsque les données grandissent. | *Que se passe-t-il si l'entrée passe de 1 000 à 10 000 000 d'éléments ?* |

### Algorithme vs implémentation

Il est utile de distinguer deux niveaux :

```text
Problème métier  -->  Algorithme (idée / étapes abstraites)  -->  Implémentation (code Python, C++, Rust...)
```

- L'**algorithme** est indépendant du langage : la recherche dichotomique reste la même idée en Python, en C++ ou sur papier.
- L'**implémentation** dépend du langage, des structures de données choisies et du matériel (CPU, mémoire cache, GPU). Un excellent algorithme mal implémenté peut être lent ; à l'inverse, optimiser du code autour d'un mauvais algorithme ne suffit généralement pas quand le volume de données explose.

### Invariants et cas limites

Pour s'assurer qu'un algorithme est **correct**, un ingénieur raisonne sur deux points :
1. **Les préconditions** : par exemple, la recherche dichotomique **exige** une séquence triée. Si cette précondition est violée, l'algorithme ne plante pas forcément, mais il renvoie silencieusement un faux résultat.
2. **L'invariant de boucle** : une propriété qui reste vraie avant et après chaque itération. Dans la recherche dichotomique, l'invariant est : *« si la cible existe dans le tableau, elle se trouve nécessairement entre les indices `low` et `high` »*. À chaque tour, l'intervalle `[low, high]` rétrécit strictement, ce qui garantit à la fois la **correction** et la **terminaison**.
3. **Les cas limites (*edge cases*)** : entrée vide (`[]`), un seul élément, cible en première ou dernière position, cible absente, doublons.

### Lien direct avec le Machine Learning

En ML, on rencontre constamment deux grandes familles d'algorithmes :
- **Algorithmes exacts / déterministes** : tri de données, jointures de tables, construction de vocabulaires, découpage train/test reproductible.
- **Algorithmes itératifs / approchés** : descente de gradient, k-means, recherche de plus proches voisins approchée (*ANN* pour la recherche vectorielle). On y surveille aussi la **convergence** (critère d'arrêt) et la **reproductibilité** (graine aléatoire).

---

## 3. Pratique / Code

Comparons concrètement la **recherche linéaire** et la **recherche dichotomique** sur 50 000 identifiants triés, en comptant le nombre exact de comparaisons.

Le script exécutable se trouve dans [`exercises/search_algorithms_demo.py`](exercises/search_algorithms_demo.py).

```python
from typing import Sequence


def linear_search(values: Sequence[int], target: int) -> tuple[int, int]:
    """Recherche séquentielle : renvoie (indice_ou_-1, nombre_de_comparaisons)."""
    comparisons = 0
    for index, value in enumerate(values):
        comparisons += 1
        if value == target:
            return index, comparisons
    return -1, comparisons


def binary_search(sorted_values: Sequence[int], target: int) -> tuple[int, int]:
    """Recherche dichotomique sur une séquence triée : renvoie (indice_ou_-1, comparaisons)."""
    low = 0
    high = len(sorted_values) - 1
    comparisons = 0

    while low <= high:
        mid = (low + high) // 2
        comparisons += 1
        guess = sorted_values[mid]

        if guess == target:
            return mid, comparisons
        if guess < target:
            low = mid + 1
        else:
            high = mid - 1

    return -1, comparisons
```

Pour exécuter le script depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/01_intro_to_algorithms/exercises/search_algorithms_demo.py"
```

Sortie réelle vérifiée :

```text
Taille du jeu de données trié : 50000 éléments

Cible     42 | Linéaire : idx=   21 (   22 étapes) | Dichotomique : idx=   21 (15 étapes)
Cible  99998 | Linéaire : idx=49999 (50000 étapes) | Dichotomique : idx=49999 (16 étapes)
Cible  50001 | Linéaire : idx=   -1 (50000 étapes) | Dichotomique : idx=   -1 (16 étapes)
```

**Observation clé :**
- Lorsque la cible est tout au début (`42`), la recherche linéaire est presque aussi rapide que la dichotomique.
- Mais dans le pire cas (fin de liste ou élément absent), la recherche linéaire effectue **50 000 comparaisons**, contre seulement **16** pour la dichotomique — un facteur supérieur à 3 000, qui grandit encore plus vite si la liste passe à 50 millions d'éléments (26 étapes seulement en dichotomique).

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier une précondition** | Appliquer une recherche dichotomique sur une liste non triée produit un résultat faux sans lever d'exception. | Documenter explicitement les préconditions et les valider (ou trier en amont si le coût est amorti). |
| **Erreur d'indice (*off-by-one*)** | Écrire `low < high` au lieu de `low <= high` ou `high = mid` au lieu de `mid - 1` peut rater un élément ou créer une boucle infinie. | Vérifier l'invariant de boucle et tester systématiquement les cas limites (liste vide, 1 élément, début, fin, absent). |
| **Choisir un algorithme complexe trop tôt** | Trier une liste pour faire une seule recherche coûte plus cher que de parcourir directement la liste une fois. | Toujours comparer le coût total (prétraitement + requêtes) : trier vaut le coup si l'on fait ensuite de nombreuses recherches. |
| **Confondre « ça marche sur un exemple » et « c'est correct »** | Un bug sur un cas limite (doublons, valeurs négatives, données vides) finit toujours par apparaître en production. | Écrire des tests unitaires ciblant les cas limites et raisonner sur la terminaison. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre un **algorithme** et son **implémentation** dans un langage comme Python ?
2. Pourquoi la recherche dichotomique est-elle garantie de se terminer en un nombre fini d'étapes ?
3. Si vous recevez un tableau non trié de 100 000 éléments et que vous ne devez y chercher qu'**une seule** valeur, vaut-il mieux trier le tableau puis faire une recherche dichotomique, ou faire directement une recherche linéaire ? Pourquoi ?

### Mini-exercice pratique

Modifie [`exercises/search_algorithms_demo.py`](exercises/search_algorithms_demo.py) pour :
1. Tester `linear_search` et `binary_search` sur trois cas limites : une liste vide `[]`, une liste à un seul élément `[7]` (cible présente et absente), et une liste de 1 000 000 d'éléments.
2. Ajouter une fonction `is_sorted(values)` et vérifier son résultat avant de lancer `binary_search` (en levant une `ValueError` si la liste n'est pas triée).

---

## 6. À retenir

- Un **algorithme** est une suite finie, précise et non ambiguë d'instructions transformant une entrée en sortie.
- On évalue un algorithme selon sa **correction**, sa **terminaison**, ses **préconditions** et son **efficacité**.
- Le choix de l'algorithme (par ex. dichotomique vs linéaire) a souvent un impact bien supérieur à toute micro-optimisation du code.
- Les **cas limites** et les **invariants de boucle** sont les outils de base pour éviter les bugs subtils (*off-by-one*, boucles infinies).
- En ingénierie, il faut toujours raisonner sur le **coût global** (prétraitement + exécution) selon le cas d'usage réel.

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Chapitre 1 (« The Role of Algorithms in Computing ») et Chapitre 2 (« Getting Started »).
- Robert Sedgewick & Kevin Wayne, *Algorithms* (4e éd.) — Chapitre 1 (« Fundamentals »).
- Documentation officielle Python — module `bisect` (implémentation standard de la recherche dichotomique) : https://docs.python.org/3/library/bisect.html
