# 4.8. Algorithmes de tri

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.8. Algorithmes de tri` (`sources/table_of_contents.md`)

---

## 1. Intuition

Trier consiste à réordonner une séquence de données selon une clé de comparaison (ordre numérique, lexicographique, chronologique ou par score de probabilité). Selon la stratégie retenue, le fonctionnement en mémoire diffère fortement : le **tri par insertion** construit progressivement un préfixe trié en insérant chaque nouvel élément à sa position exacte, tandis que le **tri fusion** découpe récursivement le tableau en deux sous-tableaux jusqu'à obtenir des sous-séquences de taille 1, puis les fusionne en ordre croissant.

En ingénierie logicielle et en Machine Learning, le tri est rarement une fin en soi : c'est une **opération fondamentale** qui rend rapides de nombreuses autres opérations — recherche binaire, calcul de médiane et de quantiles, dédoublonnage, classement des prédictions pour la courbe ROC-AUC ou sélection des *Top-k* recommandations.

---

## 2. Explication structurée

### Les critères pour évaluer un algorithme de tri

1. **Complexité temporelle** : meilleur cas, cas moyen et pire cas.
2. **Complexité spatiale** : tri **en place** (*in-place*, `O(1)` ou `O(log n)` de mémoire auxiliaire) ou **hors place** (`O(n)`).
3. **Stabilité** : un tri est **stable** s'il conserve l'ordre relatif initial des éléments ayant la même clé. C'est indispensable pour les tris multi-critères sur des tables de données (ex. trier par `score` tout en conservant un ordre préalable par `date` ou `temps d'entraînement`).

### Comparaison des principaux algorithmes

| Algorithme | Meilleur | Moyen | Pire cas | Mémoire | Stable ? | Idée clé |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tri par sélection** | `O(n^2)` | `O(n^2)` | `O(n^2)` | `O(1)` | Non | Place le minimum au début à chaque passe |
| **Tri par insertion** | `O(n)` | `O(n^2)` | `O(n^2)` | `O(1)` | Oui | Insère chaque élément à sa place ; très rapide sur données presque triées |
| **Tri fusion (*Merge Sort*)** | `O(n log n)` | `O(n log n)` | `O(n log n)` | `O(n)` | Oui | Divise en 2, trie récursivement, fusionne en `O(n)` |
| **Tri rapide (*Quick Sort*)** | `O(n log n)` | `O(n log n)` | `O(n^2)` | `O(log n)` | Non | Partitionne autour d'un pivot ; très rapide en pratique (cache CPU) |
| **Tri par tas (*Heap Sort*)** | `O(n log n)` | `O(n log n)` | `O(n log n)` | `O(1)` | Non | Utilise un tas binaire (*max-heap*) |
| **Timsort (Python natif)** | `O(n)` | `O(n log n)` | `O(n log n)` | `O(n)` | Oui | Hybride *Merge Sort* + *Insertion Sort*, exploite les sous-séquences déjà triées |

### La borne inférieure des tris par comparaisons (`Ω(n log n)`)

Tout algorithme qui trie uniquement en comparant des éléments deux à deux ne peut pas faire mieux que `Ω(n log n)` comparaisons dans le pire cas (car il existe `n!` permutations possibles et `log2(n!) = Θ(n log n)`).
- Pour aller plus vite (`O(n + k)`), il faut exploiter la structure des clés sans les comparer directement : **Counting Sort** (entiers dans un petit intervalle `[0, k]`) ou **Radix Sort** (tri chiffre par chiffre).

### Comment fonctionne *Merge Sort* (diviser pour régner)

```text
Entrée :       [42, 7, 19, 3]
Diviser :      [42, 7]     [19, 3]
Diviser :      [42] [7]    [19] [3]
Fusionner :    [7, 42]     [3, 19]
Fusionner :    [3, 7, 19, 42]
```

### En Python : `sorted()`, `list.sort()` et `heapq.nlargest()`

- **`list.sort()`** trie la liste **en place** et retourne `None` (économise la copie de la liste).
- **`sorted(iterable, key=..., reverse=...)`** retourne une **nouvelle liste** triée et accepte n'importe quel itérable.
- Les deux utilisent **Timsort** (conçu par Tim Peters pour Python) : **stable**, `O(n log n)` au pire et `O(n)` si les données sont déjà presque triées.
- **Astuce Top-k en ML** : pour extraire uniquement les `k` meilleures prédictions parmi `n` (`k << n`), un tri complet en `O(n log n)` est superflu ; `heapq.nlargest(k, ...)` le fait en `O(n log k)`.

---

## 3. Pratique / Code

Le script [`exercises/sorting_algorithms_demo.py`](exercises/sorting_algorithms_demo.py) implémente le tri par insertion et le tri fusion, illustre la **stabilité** de Timsort pour classer des expériences ML selon deux critères, et montre `heapq.nlargest` pour un Top-k.

```python
def merge_sort(values: list[int]) -> list[int]:
    """Tri fusion (diviser pour régner, stable, O(n log n) garanti)."""
    if len(values) <= 1:
        return values.copy()

    mid = len(values) // 2
    left = merge_sort(values[:mid])
    right = merge_sort(values[mid:])
    return _merge(left, right)


def _merge(left: list[int], right: list[int]) -> list[int]:
    """Fusionne deux listes déjà triées en préservant la stabilité (<=)."""
    merged: list[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/08_sorting_algorithms/exercises/sorting_algorithms_demo.py"
```

Sortie réelle vérifiée :

```text
=== Comparaison des implémentations ===
Entrée         : [42, 7, 19, 3, 19, 88, 12, 1]
Insertion sort : [1, 3, 7, 12, 19, 19, 42, 88]
Merge sort     : [1, 3, 7, 12, 19, 19, 42, 88]
Timsort native : [1, 3, 7, 12, 19, 19, 42, 88]

=== Tri multi-critères grâce à la stabilité (F1 desc, puis temps asc) ===
lgbm_v1    | F1=0.91 | temps= 9.5s
xgb_v1     | F1=0.91 | temps=25.0s
mlp_v1     | F1=0.91 | temps=41.2s
logreg_v1  | F1=0.88 | temps= 1.8s
rf_v1      | F1=0.88 | temps=12.4s

=== Top-2 via heapq.nlargest (O(n log k)) ===
lgbm_v1    | F1=0.91 | temps= 9.5s
xgb_v1     | F1=0.91 | temps=25.0s
```

**Ce que cet exemple montre :**
- Dans `_merge`, le test `<=` (et non `<`) est ce qui garantit la **stabilité** du tri fusion.
- En triant d'abord par critère secondaire (`train_seconds` croissant) puis par critère principal (`f1_score` décroissant), la stabilité de `sorted()` préserve exactement le classement secondaire en cas d'égalité de score.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Réimplémenter un tri en Python pur en production** | Un tri écrit en Python est 10 à 50× plus lent que `sorted()`/`list.sort()` implémentés en C (Timsort). | Comprendre les algorithmes pour la théorie et le choix d'architecture, mais toujours utiliser `sorted()`, `list.sort()` ou `numpy.sort()` en production. |
| **Confondre `list.sort()` et `sorted()`** | Écrire `x = my_list.sort()` assigne `None` à `x` et déclenche des bugs silencieux. | Utiliser `my_list.sort()` comme instruction autonome (mutation en place) ou `sorted(my_list)` pour garder l'original intact. |
| **Trier toute une liste juste pour obtenir le min, le max ou le Top-k** | Coûte `O(n log n)` au lieu de `O(n)` (min/max) ou `O(n log k)` (Top-k). | Utiliser `min()`, `max()`, `heapq.nlargest()` / `nsmallest()`, ou `np.argpartition()` avec NumPy. |
| **Utiliser `<` au lieu de `<=` dans une fusion** | Casse la stabilité du tri fusion sans que la sortie ne paraisse fausse sur des entiers simples. | Vérifier explicitement la stabilité avec des paires `(clé, id_original)` dans les tests. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi le tri par insertion reste-t-il utilisé à l'intérieur d'algorithmes industriels comme Timsort malgré sa complexité `O(n^2)` au pire cas ?
2. Qu'est-ce qu'un tri **stable**, et dans quel cas concret de traitement de données (ou de ML) cette propriété est-elle indispensable ?
3. Tu as 10 millions de scores de recommandation et tu veux afficher uniquement les 5 meilleurs produits. Pourquoi préférer un tas (`heapq.nlargest`) à un tri complet ?

### Mini-exercice pratique

Dans [`exercises/sorting_algorithms_demo.py`](exercises/sorting_algorithms_demo.py), ajoute une fonction `is_sorted(values: list[int]) -> bool` en `O(n)`, puis implémente un tri rapide (`quick_sort`) qui choisit le pivot au milieu de la liste.
- Vérifie que `quick_sort` produit le même résultat que `sorted()` sur une liste aléatoire, une liste déjà triée, une liste inversée et une liste vide.

---

## 6. À retenir

- Les tris élémentaires (**insertion**, **sélection**) coûtent `O(n^2)` en moyenne ; l'insertion est néanmoins très rapide en `O(n)` sur des données déjà presque triées.
- Les tris par comparaisons optimaux (**Merge Sort**, **Quick Sort**, **Heap Sort**, **Timsort**) atteignent la borne optimale `O(n log n)`.
- La **stabilité** préserve l'ordre initial en cas d'égalité et permet les tris multi-critères successifs.
- En Python, `sorted()` et `list.sort()` reposent sur **Timsort** (stable, adaptatif, implémenté en C).
- Avant de trier, demande-toi si un simple `min`/`max` (`O(n)`) ou un Top-k via `heapq` (`O(n log k)`) ne suffit pas.

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Partie II (« Sorting and Order Statistics », Chapitres 6 à 8).
- Robert Sedgewick & Kevin Wayne, *Algorithms* (4e éd.) — Chapitre 2 (« Sorting »).
- Documentation officielle Python 3 — [Sorting Techniques (Sorting HOW TO)](https://docs.python.org/3/howto/sorting.html) et module [`heapq`](https://docs.python.org/3/library/heapq.html).
