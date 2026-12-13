# 4.5. Piles, files et tables de hachage

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.5. Piles, files et tables de hachage` (`sources/table_of_contents.md`)

---

## 1. Intuition

Une liste ou un tableau générique ne suffit pas toujours : selon l'ordre dans lequel les données doivent être ajoutées, retirées ou recherchées, trois structures spécialisées permettent d'obtenir des opérations en temps constant **$O(1)$** :

- **La pile (*Stack*)** : structure **LIFO** (*Last In, First Out* — dernier entré, premier sorti) où l'insertion et la suppression se font uniquement au sommet. Elle sert par exemple à gérer la pile d'appels de fonctions (*call stack*) ou le retour en arrière (*Undo*).
- **La file (*Queue*)** : structure **FIFO** (*First In, First Out* — premier entré, premier sorti) où les éléments sont ajoutés à l'arrière et retirés à l'avant. Elle sert notamment à ordonnancer des requêtes d'inférence ou précharger des lots de données (*mini-batches*).
- **La table de hachage (*Hash Table*)** : structure clé-valeur qui applique une fonction de hachage à une clé (mot, identifiant utilisateur) pour calculer directement son indice dans un tableau interne, évitant un parcours linéaire. Elle est utilisée pour les vocabulaires NLP, la déduplication et le comptage de fréquences.

Ces trois structures sont au cœur de la quasi-totalité des systèmes logiciels et des pipelines de Machine Learning.

---

## 2. Explication structurée

### 1. La pile (*Stack* — LIFO)

Une pile n'autorise l'ajout et le retrait qu'à une seule extrémité (le **sommet**, *top*) :

```text
push(30) -->  [ 30 ]  <-- pop() renvoie 30
              [ 20 ]
              [ 10 ]
```

- **Opérations clés** : `push` (empiler), `pop` (dépiler), `peek` (lire le sommet sans le retirer) — toutes en **$O(1)$** (amorti pour `push` sur tableau dynamique).
- **En Python** : on utilise simplement `list` avec `append()` et `pop()`.
- **Usages concrets** : pile d'appels de fonctions (*call stack*), annulation (*Undo*), vérification de syntaxe/parenthèses, parcours en profondeur (**DFS**) d'un arbre ou d'un graphe.

### 2. La file (*Queue* — FIFO)

Une file ajoute les éléments à l'arrière (*enqueue*) et les retire à l'avant (*dequeue*) :

```text
dequeue() <-- [ 10 | 20 | 30 ] <-- enqueue(40)
```

- **Opérations clés** : `enqueue` et `dequeue` en **$O(1)$**.
- **En Python** : **ne pas utiliser `list.pop(0)`** (qui coûte $O(n)$). Utiliser **`collections.deque`** (`append()` à droite et `popleft()` à gauche, toutes deux en **$O(1)$**).
- **Usages concrets** : file de tâches ou de requêtes d'inférence ML, préchargement asynchrone de mini-batchs (*data loader*), parcours en largeur (**BFS**) d'un graphe.

### 3. La table de hachage (*Hash Table*)

Une table de hachage associe des **clés** à des **valeurs** grâce à une **fonction de hachage** $h(\text{clé})$ qui transforme une clé (chaîne, entier, tuple immuable) en un indice de tableau :

```text
"modèle" --(hash)--> 7482193 --(% taille_table)--> indice 3 --> [ ..., ("modèle", 1), ... ]
```

- **Collisions** : deux clés différentes peuvent tomber sur le même indice. Les tables de hachage gèrent ces collisions par **chaînage** (*chaining*, une petite liste par case) ou **adressage ouvert** (*open addressing*, comme dans `dict` en CPython, qui sonde une autre case libre).
- **Facteur de charge (*load factor*)** : ratio $\alpha = \frac{\text{nombre d'éléments}}{\text{taille du tableau}}$. Quand $\alpha$ devient trop grand, la table est redimensionnée automatiquement pour préserver la vitesse.
- **Clés hachables (*hashable*)** : en Python, une clé de `dict` ou un élément de `set` doit être **immuable** (`str`, `int`, `tuple` d'immuables). Une `list` n'est pas hachable car son hash changerait si on la modifiait.
- **En Python** : `dict` (clé → valeur) et `set` (clés uniques uniquement).
- **Usages concrets en ML** : dictionnaire `token -> id` d'un tokenizer NLP, comptage de fréquences (`collections.Counter`), *feature hashing* (*hashing trick*), cache de prédictions, déduplication rapide d'exemples.

### Tableau récapitulatif des complexités

| Structure | Implémentation Python recommandée | Insertion | Suppression | Recherche |
| :--- | :--- | :--- | :--- | :--- |
| **Pile (LIFO)** | `list` (`append` / `pop`) | $O(1)$ amorti | $O(1)$ | $O(n)$ |
| **File (FIFO)** | `collections.deque` (`append` / `popleft`) | $O(1)$ | $O(1)$ | $O(n)$ |
| **Table de hachage** | `dict` / `set` | $O(1)$ moy. ($O(n)$ pire cas) | $O(1)$ moy. ($O(n)$ pire cas) | $O(1)$ moy. ($O(n)$ pire cas) |

---

## 3. Pratique / Code

Le script [`exercises/stacks_queues_hash_demo.py`](exercises/stacks_queues_hash_demo.py) met en œuvre les trois structures sur des cas concrets : validation de parenthèses (pile), file de requêtes d'inférence (`deque`) et construction d'un vocabulaire NLP (`dict`).

```python
from collections import deque


def is_balanced_parentheses(expression: str) -> bool:
    """Utilise une pile (LIFO) pour vérifier l'équilibre des parenthèses/crochets."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []

    for char in expression:
        if char in pairs.values():
            stack.append(char)  # push en O(1) amorti
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:  # pop en O(1)
                return False
    return len(stack) == 0


def process_inference_queue(requests: list[str]) -> list[str]:
    """Traite des requêtes d'inférence dans l'ordre d'arrivée (FIFO) avec deque."""
    queue: deque[str] = deque(requests)
    processed: list[str] = []
    while queue:
        req = queue.popleft()  # O(1), contrairement à list.pop(0) qui est O(n)
        processed.append(f"traité:{req}")
    return processed


def build_vocab_index(tokens: list[str]) -> dict[str, int]:
    """Construit une table de hachage token -> id entier (comme un tokenizer NLP)."""
    vocab: dict[str, int] = {}
    for token in tokens:
        if token not in vocab:  # recherche O(1) en moyenne
            vocab[token] = len(vocab)
    return vocab
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/05_stacks_queues_hash_tables/exercises/stacks_queues_hash_demo.py"
```

Sortie réelle vérifiée :

```text
=== 1. Pile (LIFO) : vérification de parenthèses ===
  (a + [b * c])   -> équilibrée : True
  ([)]            -> équilibrée : False
  ((x + 1)        -> équilibrée : False

=== 2. File (FIFO) : requêtes d'inférence ===
  Ordre traité : ['traité:img_01', 'traité:img_02', 'traité:img_03']

=== 3. Table de hachage (dict) : vocabulaire NLP ===
  Vocabulaire : {'le': 0, 'modèle': 1, 'apprend': 2, 'sur': 3, 'de': 4, 'données': 5}
  Texte encodé : [0, 1, 2, 3, 0, 1, 4, 5]
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Utiliser `list.pop(0)` comme file FIFO** | Chaque `pop(0)` décale toute la liste ($O(n)$), rendant le traitement de $n$ requêtes quadratique $O(n^2)$. | Toujours utiliser `collections.deque` (ou `queue.Queue` en contexte multi-thread) pour une file. |
| **Chercher dans une `list` au lieu d'un `set`** | `token in vocab_list` parcourt toute la liste ($O(n)$) à chaque mot. | Convertir en `set` ou `dict` dès que l'on effectue plusieurs tests d'appartenance. |
| **Utiliser un objet mutable comme clé de `dict`** | Python lève `TypeError: unhashable type: 'list'` (ou un objet personnalisé mal haché brise la table). | Utiliser des clés immuables (`str`, `int`, `tuple`, `frozenset`). |
| **Oublier le coût mémoire d'une table de hachage** | Pour limiter les collisions, une table de hachage garde de l'espace libre et consomme plus de RAM qu'un tableau compact. | Sur de très grands volumes numériques indexés par entiers contigus `0..n-1`, préférer un tableau (ou NumPy) à un `dict`. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre **LIFO** et **FIFO** ? Donne un exemple concret d'utilisation pour chacune.
2. Pourquoi une `list` Python ne peut-elle pas être utilisée comme clé d'un `dict`, contrairement à un `tuple` d'entiers ?
3. Pourquoi la recherche dans une table de hachage est-elle $O(1)$ **en moyenne** mais $O(n)$ **dans le pire cas** ?

### Mini-exercice pratique

Ajoute une fonction `word_frequencies(tokens: list[str]) -> dict[str, int]` dans [`exercises/stacks_queues_hash_demo.py`](exercises/stacks_queues_hash_demo.py) qui compte le nombre d'occurrences de chaque mot en une seule passe $O(n)$ à l'aide d'un `dict` (sans `Counter`), puis affiche les 3 mots les plus fréquents d'une phrase de test.

---

## 6. À retenir

- Une **pile (LIFO)** empile et dépile au sommet en $O(1)$ : en Python, `list` avec `append()` / `pop()`.
- Une **file (FIFO)** ajoute à l'arrière et retire à l'avant en $O(1)$ : en Python, **`collections.deque`** avec `append()` / `popleft()`.
- Une **table de hachage** (`dict`, `set`) offre insertion, suppression et recherche en **$O(1)$ en moyenne** grâce à une fonction de hachage et une gestion des collisions.
- Les clés d'une table de hachage doivent être **immuables (hachables)**.
- Choisir `set`/`dict` au lieu de `list` pour des recherches répétées est l'une des optimisations les plus rentables en Python et dans les pipelines ML.

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Chapitre 10 (« Stacks and Queues ») et Chapitre 11 (« Hash Tables »).
- Documentation officielle Python — `collections.deque` : https://docs.python.org/3/library/collections.html#collections.deque
- Documentation officielle Python — Types `dict` et `set` : https://docs.python.org/3/library/stdtypes.html#mapping-types-dict
