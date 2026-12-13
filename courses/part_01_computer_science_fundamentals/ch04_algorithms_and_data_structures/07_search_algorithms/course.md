# 4.7. Algorithmes de recherche

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.7. Algorithmes de recherche` (`sources/table_of_contents.md`)

---

## 1. Intuition

Supposons que l'on recherche un identifiant ou un horodatage précis dans un tableau trié de 50 000 éléments. Parcourir les éléments un par un depuis l'index `0` jusqu'à trouver la cible oblige à effectuer jusqu'à 50 000 comparaisons : c'est la **recherche linéaire**. En exploitant le fait que le tableau est trié, on compare directement la cible à l'élément situé à l'index médian : selon que la cible est plus petite ou plus grande, on élimine d'un seul coup la moitié de l'intervalle, puis on répète l'opération sur la moitié restante : c'est la **recherche binaire** (ou dichotomique), qui trouve la réponse en au plus 16 comparaisons.

En informatique et en Machine Learning, **chercher** est l'une des opérations les plus fréquentes : retrouver un identifiant dans un jeu de données, localiser un seuil de décision optimal, explorer les étapes d'un graphe de pipeline ou retrouver les voisins les plus proches d'un point. Le choix de l'algorithme de recherche dépend directement de la **structure des données** (triées, hachées ou reliées en graphe) et change l'ordre de grandeur du temps d'exécution : passer de `O(n)` à `O(log n)` ou `O(1)` divise souvent le temps de calcul par plusieurs milliers.

---

## 2. Explication structurée

### Les grandes familles d'algorithmes de recherche

| Algorithme | Prérequis sur les données | Complexité temps (pire cas) | Complexité mémoire | Usage typique |
| :--- | :--- | :--- | :--- | :--- |
| **Recherche linéaire** | Aucun | `O(n)` | `O(1)` | Petites listes, données non triées, flux |
| **Recherche binaire** | Tableau trié + accès direct `O(1)` | `O(log n)` | `O(1)` (itératif) | Horodatages, scores triés, seuils monotones |
| **Table de hachage (`set`/`dict`)** | Clé hachable | `O(1)` en moyenne (`O(n)` pire cas) | `O(n)` | Appartenance, jointures, index par ID |
| **BFS (Parcours en largeur)** | Graphe / arbre | `O(V + E)` | `O(V)` | Plus court chemin (graphe non pondéré) |
| **DFS (Parcours en profondeur)** | Graphe / arbre | `O(V + E)` | `O(V)` | Détection de cycles, exploration exhaustive |

### 1. Recherche linéaire (`O(n)`)

Elle parcourt les éléments un par un jusqu'à trouver la cible ou atteindre la fin.
- **Avantage** : fonctionne sur n'importe quel itérable, sans prétraitement ni mémoire supplémentaire.
- **Limite** : pour 1 million d'éléments, il faut en moyenne 500 000 comparaisons (et 1 000 000 si l'élément est absent).

### 2. Recherche binaire / dichotomique (`O(log n)`)

À chaque étape, l'intervalle `[left, right]` est divisé par 2 en comparant l'élément du milieu `mid` à la cible :

```text
Tableau trié : [10, 20, 30, 40, 50, 60, 70]   Cible = 60
Étape 1 : left=0, right=6, mid=3 (40 < 60) -> élimine [10..40]
Étape 2 : left=4, right=6, mid=5 (60 == 60) -> trouvé à l'index 5 !
```

- Pour `n = 1 000 000`, `log2(1 000 000) ≈ 20` comparaisons suffisent au maximum.
- **Généralisation puissante (recherche binaire sur une condition monotone)** : dès qu'une fonction passe une seule fois de `False` à `True` (ex. « la précision au seuil `t` est-elle >= 0,90 ? »), on peut trouver le **premier** ou le **dernier** point valide en `O(log n)`. En Python, le module standard `bisect` (`bisect_left`, `bisect_right`) fournit cette implémentation directement en C.

### 3. Recherche dans les graphes : BFS vs DFS

Lorsque l'espace de recherche n'est pas une liste mais un **graphe** (états d'un jeu, réseau routier, dépendances d'un pipeline ML) :
- **BFS (*Breadth-First Search*)** explore niveau par niveau à l'aide d'une **file** (`collections.deque`). Il garantit de trouver le **plus court chemin en nombre d'arêtes**.
- **DFS (*Depth-First Search*)** plonge le plus loin possible le long d'une branche via une **pile** (ou la récursivité) avant de revenir en arrière (*backtracking*). Il est utile pour vérifier l'accessibilité, détecter un cycle dans un DAG de pipeline ou parcourir un arbre.

### Liens directs avec l'ingénierie Machine Learning

- **Calibration et choix de seuil** : trouver par dichotomie le seuil de probabilité qui garantit une précision ou un taux de faux positifs cible.
- **Séries temporelles** : découper un journal d'événements trié par `timestamp` avec `bisect_left` pour éviter toute fuite temporelle (*data leakage*).
- **Recherche de plus proches voisins (*k-NN*)** : une recherche linéaire exacte en `O(n * d)` devient lente sur de gros jeux de données ; on utilise alors des structures de recherche dédiées (KD-Trees, Ball Trees, ou recherche approximative ANN comme HNSW).

---

## 3. Pratique / Code

Le script [`exercises/search_algorithms_demo.py`](exercises/search_algorithms_demo.py) compare la recherche linéaire et la recherche binaire en comptant les comparaisons, utilise `bisect_left` pour sélectionner un seuil de classification, et exécute un BFS sur un graphe de pipeline ML.

```python
from bisect import bisect_left


def binary_search(sorted_values: list[float], target: float) -> tuple[int, int]:
    """Recherche binaire sur une liste triée : retourne (index, nb_comparaisons)."""
    left = 0
    right = len(sorted_values) - 1
    comparisons = 0

    while left <= right:
        mid = left + (right - left) // 2
        comparisons += 1
        if sorted_values[mid] == target:
            return mid, comparisons
        if sorted_values[mid] < target:
            left = mid + 1
        else:
            right = mid - 1

    return -1, comparisons
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/07_search_algorithms/exercises/search_algorithms_demo.py"
```

Sortie réelle vérifiée :

```text
=== Recherche linéaire vs binaire (n = 10 000) ===
Linéaire : index=8742, comparaisons=8743
Binaire  : index=8742, comparaisons=13

=== Recherche de seuil avec bisect_left ===
Premier seuil avec précision >= 0.90 : 0.7

=== Plus court chemin BFS dans un graphe de pipeline ===
raw_data -> clean_data -> features -> train_model -> evaluate -> deploy
```

**Ce que cet exemple montre :**
- Sur 10 000 éléments, la recherche binaire effectue **13 comparaisons** contre **8 743** pour la recherche linéaire (un facteur > 670).
- `bisect_left` évite d'écrire une boucle binaire manuelle sujette aux bugs d'indices (*off-by-one*).

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Appliquer une recherche binaire sur une liste non triée** | L'algorithme élimine la mauvaise moitié et retourne un résultat faux sans lever d'erreur. | Vérifier explicitement l'invariant de tri ou utiliser `set`/`dict` si les données ne sont pas triées. |
| **Trier à chaque requête pour faire une recherche binaire** | Un tri coûte `O(n log n)` : pour une seule recherche, la recherche linéaire `O(n)` est plus rapide ! | Amortir le tri sur de nombreuses requêtes (ou construire un `dict`/`set` en `O(n)`). |
| **Erreurs de bornes (*off-by-one*) et boucles infinies** | Une mauvaise mise à jour (`left = mid` au lieu de `mid + 1`) peut bloquer la boucle indéfiniment. | Utiliser `bisect_left`/`bisect_right` en production et tester les cas limites (liste vide, 1er et dernier élément, élément absent). |
| **Oublier l'ensemble `visited` en BFS/DFS** | Dans un graphe contenant un cycle, l'algorithme tourne en boucle infinie. | Marquer chaque nœud comme visité **dès son ajout** dans la file (pas seulement lors de sa sortie). |

---

## 5. Vérification

### Questions de compréhension

1. Tu as une liste non triée de 100 000 identifiants. Tu dois faire **une seule** recherche, puis dans un second scénario **50 000** recherches. Quelle stratégie choisis-tu dans chaque cas et pourquoi ?
2. Pourquoi la recherche binaire ne fonctionne-t-elle pas efficacement en `O(log n)` sur une liste chaînée, même si celle-ci est triée ?
3. Dans un graphe non pondéré, pourquoi BFS garantit-il le plus court chemin alors que DFS ne le garantit pas ?

### Mini-exercice pratique

Dans [`exercises/search_algorithms_demo.py`](exercises/search_algorithms_demo.py), ajoute une fonction `count_in_range(sorted_values: list[float], low: float, high: float) -> int` qui compte en `O(log n)` le nombre d'éléments compris dans `[low, high]` (bornes incluses) à l'aide de `bisect_left` et `bisect_right`.
- Vérifie ton implémentation sur une liste contenant des doublons (ex. `[1, 2, 2, 2, 5, 7]` avec `low=2, high=5` → doit retourner `4`).

---

## 6. À retenir

- La **recherche linéaire** (`O(n)`) ne demande aucun prérequis ; elle reste le meilleur choix pour une recherche unique sur des données non triées.
- La **recherche binaire** (`O(log n)`) exige des données triées (ou une propriété monotone) et un accès direct par index ; en Python, privilégie le module standard `bisect`.
- Une **table de hachage** (`set`/`dict`) offre une recherche en `O(1)` moyen au prix d'une mémoire `O(n)`.
- Pour les graphes, **BFS** trouve le plus court chemin en nombre d'arêtes grâce à une file (`deque`), tandis que **DFS** explore en profondeur.
- Le coût de préparation des données (tri ou indexation) doit toujours être mis en balance avec le nombre de requêtes prévues.

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Chapitres 2 et 20 (« Elementary Graph Algorithms »).
- Documentation officielle Python 3 — Module [`bisect`](https://docs.python.org/3/library/bisect.html) et [`collections.deque`](https://docs.python.org/3/library/collections.html#collections.deque).
- Stuart Russell & Peter Norvig, *Artificial Intelligence: A Modern Approach* (4e éd.) — Chapitre 3 (« Solving Problems by Searching »).
