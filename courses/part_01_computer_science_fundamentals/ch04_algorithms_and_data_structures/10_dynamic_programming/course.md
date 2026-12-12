# 4.10. Programmation dynamique

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.10. Programmation dynamique` (`sources/table_of_contents.md`)

---

## 1. Intuition

Au point `4.9`, nous avons vu que le calcul récursif naïf de `Fibonacci(20)` effectuait **21 891 appels** alors qu'il n'existe que 21 valeurs distinctes (`fib(0)` à `fib(20)`). Pourquoi un tel gaspillage ? Parce que l'algorithme oublie aussitôt ce qu'il vient de calculer et recalcule `fib(5)` des centaines de fois.

La **programmation dynamique (DP)** repose sur une idée simple et redoutablement efficace : **décomposer un problème complexe en sous-problèmes plus petits, résoudre chaque sous-problème une seule fois, et stocker son résultat pour le réutiliser**. On troque un peu de mémoire contre un gain de temps souvent spectaculaire (passage d'un temps exponentiel `O(2^n)` à un temps polynomial `O(n)` ou `O(n * m)`).

---

## 2. Explication structurée

### Les 2 propriétés indispensables

Un problème se prête à la programmation dynamique s'il vérifie deux conditions :
1. **Sous-structure optimale (*optimal substructure*)** : la solution optimale du problème global peut être construite à partir des solutions optimales de ses sous-problèmes.
2. **Chevauchement des sous-problèmes (*overlapping subproblems*)** : les mêmes sous-problèmes apparaissent à de multiples reprises. *(Contre-exemple : dans le tri fusion, les sous-tableaux sont disjoints ; c'est du « diviser pour régner », pas de la DP.)*

### Top-Down (mémoïsation) vs Bottom-Up (tabulation)

Il existe deux façons d'implémenter un algorithme de programmation dynamique :

| Approche | Principe | Avantages | Limites |
| :--- | :--- | :--- | :--- |
| **Top-Down (mémoïsation)** | On part du problème initial (récursif) et on met en cache chaque résultat (`dict` ou `@functools.lru_cache`). | Très intuitif ; ne calcule que les sous-problèmes réellement atteints. | Surcoût de la pile d'appels ; risque de `RecursionError` si la profondeur est grande. |
| **Bottom-Up (tabulation)** | On remplit itérativement un tableau `dp` des cas de base vers la cible. | Pas de `RecursionError` ; souvent plus rapide ; permet de réduire la mémoire (ex. `O(n)` → `O(1)`). | Demande de déterminer explicitement l'ordre de remplissage du tableau. |

### Méthode en 4 étapes pour concevoir une solution DP

1. **Définir l'état** : que représente `dp[i]` (ou `dp[i][j]`) ? *(Ex. pour la distance d'édition : `dp[i][j]` = nombre minimal d'opérations pour transformer les `i` premiers caractères de `source` en les `j` premiers caractères de `target`.)*
2. **Écrire la relation de récurrence (transition)** : comment calculer `dp[i][j]` à partir d'états déjà connus ?
3. **Fixer les cas de base** : quelles valeurs connaît-on sans calcul (`dp[0][j] = j`, `dp[i][0] = i`) ?
4. **Choisir l'ordre de calcul** (et optimiser l'espace si la ligne `i` ne dépend que de la ligne `i - 1`).

### Applications majeures en Machine Learning et IA

- **NLP & évaluation de modèles** : **distance de Levenshtein** (correction orthographique, *Word Error Rate* en reconnaissance vocale, *Character Error Rate* en OCR).
- **Sélection sous contrainte (Sac à dos 0/1)** : choisir un sous-ensemble de *features* (ou de modèles) qui maximise le gain prédictif sous un budget strict de latence ou de mémoire.
- **Modèles de séquences** : **algorithme de Viterbi** (décodage de la séquence d'états la plus probable dans un HMM ou un CRF) et *Dynamic Time Warping* (alignement de séries temporelles).
- **Apprentissage par renforcement (RL)** : les équations de **Bellman** (*Value Iteration*, *Policy Iteration*) sont une application directe de la programmation dynamique.

---

## 3. Pratique / Code

Le script [`exercises/dynamic_programming_demo.py`](exercises/dynamic_programming_demo.py) présente :
1. `Fibonacci(30)` en top-down (`@lru_cache`) et en bottom-up (`O(1)` mémoire).
2. La **distance de Levenshtein** (`O(m * n)`).
3. Un **sac à dos 0/1** appliqué à la sélection de *features* ML sous un budget de latence de `10 ms`.

```python
def levenshtein_distance(source: str, target: str) -> int:
    """Calcule la distance d'édition minimale (insertion, suppression, substitution)."""
    m, n = len(source), len(target)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if source[i - 1] == target[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # suppression
                dp[i][j - 1] + 1,        # insertion
                dp[i - 1][j - 1] + cost, # substitution (ou identique si cost == 0)
            )
    return dp[m][n]
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/10_dynamic_programming/exercises/dynamic_programming_demo.py"
```

Sortie réelle vérifiée :

```text
=== Fibonacci(30) ===
Top-down (lru_cache) : valeur=832040, calculs uniques=31
Bottom-up (O(1) mem) : valeur=832040

=== Distance de Levenshtein ===
  'chat' -> 'chats' : distance = 1
  'machine' -> 'machin' : distance = 1
  'algorithme' -> 'logarithme' : distance = 3

=== Sélection de features (budget = 10 ms) ===
Gain maximal : 56 points
Features retenues : ['user_age', 'rolling_7d_clicks', 'geo_distance']
```

**Ce que cet exemple montre :**
- Pour `Fibonacci(30)`, la mémoïsation ne fait que **31 calculs uniques** (contre plus de 2,6 millions d'appels en récursif naïf).
- Sur la sélection de *features*, une approche gloutonne qui prendrait d'abord la feature au plus fort gain (`text_embedding`, 8 ms, 42 pts) + `user_age` (2 ms, 10 pts) n'atteindrait que **52 points**, alors que la programmation dynamique trouve la combinaison optimale à **56 points**.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Choisir un état `dp` mal défini** | Si l'état ne capture pas toute l'information nécessaire aux décisions futures, la récurrence est fausse. | Formuler en une phrase précise ce que représente `dp[...]` avant d'écrire une seule ligne de code. |
| **Appliquer un algorithme glouton alors que le problème requiert de la DP** | Un choix localement optimal (ex. meilleur gain immédiat dans le sac à dos 0/1) peut mener à une solution globalement sous-optimale. | Tester sur un petit contre-exemple ; si le choix glouton échoue, passer à la DP. |
| **Exploser la mémoire avec une table 2D inutile** | Une table `n × m` de `10^4 × 10^4` consomme plusieurs centaines de Mo. | Lorsque la ligne `i` ne dépend que de `i - 1`, ne conserver que deux lignes (ou une seule parcourue à l'envers). |
| **Utiliser `@lru_cache` avec des arguments mutables (`list`, `dict`)** | Python lève `TypeError: unhashable type` car les clés du cache doivent être hachables. | Passer des indices entiers ou des `tuple` immuables comme paramètres de la fonction mémoïsée. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi le tri fusion (*Merge Sort*) n'est-il **pas** un algorithme de programmation dynamique, bien qu'il décompose le problème en sous-problèmes ?
2. Quels sont les avantages et les limites de `@functools.lru_cache` (top-down) par rapport à une table itérative (bottom-up) ?
3. Dans le problème du sac à dos 0/1 de l'exemple, pourquoi la stratégie gloutonne « prendre d'abord la feature qui apporte le plus de points » échoue-t-elle ?

### Mini-exercice pratique

Dans [`exercises/dynamic_programming_demo.py`](exercises/dynamic_programming_demo.py), écris une fonction `min_coins(coins: list[int], amount: int) -> int` (problème du rendu de monnaie) en **bottom-up** qui retourne le nombre minimal de pièces nécessaires pour former `amount` (ou `-1` si impossible).
- Teste sur `coins=[1, 3, 4], amount=6` : la réponse optimale est `2` (`3 + 3`), alors qu'un glouton donnerait `3` (`4 + 1 + 1`).

---

## 6. À retenir

- La **programmation dynamique** résout les problèmes présentant une **sous-structure optimale** et un **chevauchement des sous-problèmes**.
- Son principe fondamental : mémoriser chaque sous-problème résolu pour ne jamais le recalculer.
- Deux styles équivalents en complexité temporelle : **top-down** (récursion + mémoïsation) et **bottom-up** (tabulation itérative, souvent optimisable en mémoire).
- La clé de réussite est la **définition précise de l'état `dp`** et de la **relation de récurrence**.
- La DP est omniprésente en IA/ML : distance d'édition (NLP), Viterbi (séquences), sac à dos (sélection sous contraintes) et équations de Bellman (RL).

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Chapitre 14 (« Dynamic Programming »).
- Documentation officielle Python 3 — [`functools.lru_cache`](https://docs.python.org/3/library/functools.html#functools.lru_cache).
- Richard S. Sutton & Andrew G. Barto, *Reinforcement Learning: An Introduction* (2e éd.) — Chapitre 4 (« Dynamic Programming »).
