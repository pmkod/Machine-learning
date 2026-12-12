# 4.11. Résolution de problèmes algorithmiques

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.11. Résolution de problèmes algorithmiques` (`sources/table_of_contents.md`)

---

## 1. Intuition

Face à un problème algorithmique nouveau — qu'il s'agisse d'optimiser un pipeline de données lent en production ou de résoudre un exercice technique — l'erreur la plus fréquente est de se jeter immédiatement sur le clavier en espérant « tomber » sur la bonne astuce.

Les bons ingénieurs ne devinent pas : ils suivent une **méthode systématique** et reconnaissent des **motifs récurrents (*patterns*)**. En commençant par comprendre les contraintes, en écrivant d'abord une solution simple mais correcte (*force brute*), puis en identifiant exactement où le temps est perdu, on transforme un problème intimidant en une démarche reproductible.

---

## 2. Explication structurée

### Une méthode d'ingénieur en 6 étapes

1. **Clarifier l'énoncé et les contraintes** : types d'entrée, valeurs négatives ou nulles, doublons, taille maximale `n`, budget temps/mémoire.
   - *Règle empirique de complexité* : en Python, ~`10^7` opérations élémentaires prennent de l'ordre d'une seconde. Si `n = 10^5`, une solution `O(n^2)` (`10^10` opérations) est trop lente ; il faut viser `O(n log n)` ou `O(n)`.
2. **Tracer de petits exemples et lister les cas limites** : liste vide `[]`, un seul élément, tous les éléments identiques, déjà trié, valeurs extrêmes.
3. **Formuler une solution force brute (*brute force*)** : même lente (`O(n^2)` ou `O(n * k)`), elle valide ta compréhension du problème et servira d'**oracle de test** pour vérifier la version optimisée.
4. **Identifier le goulot d'étranglement et choisir le bon pattern** : quel travail est répété inutilement ? Quelle structure de données (`dict`, `set`, `deque`, `heapq`) supprime cette redondance ?
5. **Implémenter proprement** : noms explicites, annotations de types, invariants clairs, gestion des entrées invalides.
6. **Vérifier et tester** : tester les cas limites à la main et comparer la version optimisée contre la force brute sur des entrées variées (*differential testing*).

### Boîte à outils des patterns essentiels

| Pattern | Indice dans le problème | Complexité typique | Application Data / ML |
| :--- | :--- | :--- | :--- |
| **Table de hachage (`dict`/`set`)** | Recherche de complément, fréquences, dédoublonnage | `O(n)` temps, `O(n)` espace | Comptage de tokens (NLP), jointures d'IDs, Two Sum |
| **Fenêtre glissante (*Sliding Window*)** | Sous-tableau ou sous-chaîne **contiguë** de taille `k` ou variable | `O(n)` temps, `O(1)`/`O(k)` espace | Moyennes mobiles, détection de pics de latence |
| **Deux pointeurs (*Two Pointers*)** | Tableau trié, paires, filtrage/partitionnement en place | `O(n)` temps, `O(1)` espace | Fusion de flux triés, suppression de doublons |
| **Sommes préfixes (*Prefix Sum*)** | Nombreuses requêtes de somme sur des intervalles `[l, r]` | `O(n)` précalcul, `O(1)`/requête | Agrégations rapides sur séries temporelles |
| **Recherche binaire (`4.7`)** | Données triées ou propriété monotone | `O(log n)` | Sélection de seuil de classification |
| **Tas / File de priorité (`heapq`)** | Top-k éléments, flux continu | `O(n log k)` | Top-k recommandations, *beam search* |
| **Algorithme glouton (*Greedy*)** | Choix localement optimal garanti globalement optimal | `O(n log n)` | Planification d'intervalles, codage de Huffman |
| **Programmation dynamique (`4.10`)** | Optimisation + sous-problèmes qui se chevauchent | `O(n)` à `O(n * m)` | Distance d'édition, sac à dos, Viterbi |
| **BFS / DFS (`4.7`)** | Graphes, arbres, chemins, composantes connexes | `O(V + E)` | Dépendances de pipelines (DAG), arbres de décision |

### Exemple de raisonnement : passer de `O(n * k)` à `O(n)`

Pour calculer la moyenne maximale sur toutes les fenêtres contiguës de taille `k` :
- **Force brute** : recalcule `sum(values[i : i + k])` à chaque position → `O(n * k)`.
- **Observation du gaspillage** : entre la fenêtre `[i, i+k-1]` et `[i+1, i+k]`, `k - 1` éléments sont identiques !
- **Fenêtre glissante** : il suffit d'ajouter le nouvel élément entrant et de soustraire l'élément sortant en `O(1)` → total `O(n)`.

```text
Fenêtre 1 : [12, 15, 48]  52  45   somme = 75
Fenêtre 2 :  12 [15, 48, 52]  45   somme = 75 - 12 + 52 = 115
```

---

## 3. Pratique / Code

Le script [`exercises/problem_solving_patterns.py`](exercises/problem_solving_patterns.py) met en pratique la démarche complète (**force brute → optimisation → vérification par assertion et cas limites**) sur deux problèmes classiques : la **fenêtre glissante** (pic de latence d'inférence) et la **table de hachage** (*Two Sum*).

```python
def max_window_average_sliding(values: list[float], k: int) -> float:
    """Fenêtre glissante : O(n). Met à jour la somme en O(1) à chaque pas."""
    if k <= 0 or k > len(values):
        raise ValueError("k doit être compris entre 1 et len(values).")
    window_sum = sum(values[:k])
    best_sum = window_sum
    for i in range(k, len(values)):
        window_sum += values[i] - values[i - k]
        if window_sum > best_sum:
            best_sum = window_sum
    return best_sum / k
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/11_algorithmic_problem_solving/exercises/problem_solving_patterns.py"
```

Sortie réelle vérifiée :

```text
=== Pattern 1 : Fenêtre glissante (Sliding Window) ===
Latences (ms) : [12.0, 15.0, 48.0, 52.0, 45.0, 18.0, 14.0, 20.0]
Pic moyen sur fenêtre k=3 (force brute) : 48.33 ms
Pic moyen sur fenêtre k=3 (optimisé)    : 48.33 ms

=== Pattern 2 : Table de hachage (Two Sum) ===
Poids : [14, 7, 23, 9, 11, 30], cible = 20
Force brute O(n^2) : indices = (3, 4)
Hash map    O(n)   : indices = (3, 4)
Tests des cas limites : OK
```

**Ce que cet exemple montre :**
- La solution force brute joue un rôle concret d'ingénierie : elle sert de référence fiable (`assert`) pour prouver que la version optimisée renvoie exactement le même résultat.
- Les cas limites (liste vide, 1 élément, absence de solution) sont vérifiés explicitement avant de considérer la fonction terminée.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Coder avant d'avoir compris les contraintes** | On choisit une complexité inadaptée ou on rate des cas comme les nombres négatifs ou les doublons. | Toujours clarifier la taille maximale `n`, le domaine des valeurs et les cas limites avant de coder. |
| **Optimiser prématurément un code qui n'est pas encore correct** | Un code complexe et faux est beaucoup plus dur à déboguer qu'une baseline simple. | Construire d'abord une solution brute claire, la tester, puis optimiser le goulot identifié. |
| **Négliger le compromis temps / mémoire** | Passer de `O(n^2)` à `O(n)` via un `dict` consomme `O(n)` de RAM — parfois inacceptable sur de très gros volumes. | Toujours expliciter **les deux** complexités (temps et espace) pour justifier le choix technique. |
| **Tester uniquement le « cas nominal »** | Les bugs en production surviennent presque toujours sur les bords (`[]`, `k > n`, doublons, division par zéro). | Écrire systématiquement des assertions sur les cas limites et, si possible, un test aléatoire comparé à la force brute. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi est-il souvent utile de commencer par concevoir une solution **force brute**, même si l'on sait qu'elle est trop lente pour les données finales ?
2. Tu reçois un tableau de `n = 200 000` mesures et on te demande `100 000` fois la somme des valeurs entre un indice `left` et un indice `right`. Quel pattern de la boîte à outils choisis-tu et quelle est sa complexité totale ?
3. Comment décides-tu entre utiliser une **table de hachage** (`O(n)` temps, `O(n)` espace) et un **tri + deux pointeurs** (`O(n log n)` temps, `O(1)` espace auxiliaire) pour chercher une paire ?

### Mini-exercice pratique

Dans [`exercises/problem_solving_patterns.py`](exercises/problem_solving_patterns.py), implémente une fonction `range_sum_queries(values: list[int], queries: list[tuple[int, int]]) -> list[int]` utilisant le pattern **somme préfixe (*Prefix Sum*)** pour répondre à chaque requête `(left, right)` (bornes incluses) en `O(1)`.
- Vérifie que ta fonction donne exactement le même résultat qu'une version force brute (`sum(values[l : r + 1])`) sur au moins 4 requêtes, dont `(0, 0)` et `(0, len(values) - 1)`.

---

## 6. À retenir

- Résoudre un problème algorithmique suit une méthode reproductible : **contraintes → exemples & cas limites → force brute → optimisation par pattern → tests**.
- Les contraintes de taille (`n`) guident directement la complexité cible (`O(n^2)`, `O(n log n)`, `O(n)` ou `O(log n)`).
- La majorité des problèmes pratiques se ramènent à une dizaine de **patterns** clés (hash map, fenêtre glissante, deux pointeurs, préfixes, recherche binaire, tas, glouton, DP, BFS/DFS).
- La solution force brute est un excellent **oracle de test** pour valider une implémentation optimisée.
- En ingénierie ML comme en génie logiciel, toute optimisation est un **compromis** explicite entre temps de calcul, mémoire et lisibilité du code.

---

## Références

- George Pólya, *How to Solve It* (Princeton University Press) — Méthode générale de résolution de problèmes.
- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Stratégies de conception et analyse d'algorithmes.
- Steven S. Skiena, *The Algorithm Design Manual* (3e éd.) — Guide pratique de sélection d'algorithmes et de structures de données.
