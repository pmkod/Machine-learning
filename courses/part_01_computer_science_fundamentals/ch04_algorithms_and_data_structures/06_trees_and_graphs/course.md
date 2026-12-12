# 4.6. Arbres et graphes

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.6. Arbres et graphes` (`sources/table_of_contents.md`)

---

## 1. Intuition

Jusqu'ici, nous avons vu des structures **linéaires** (les éléments se suivent en ligne : tableaux, listes chaînées, piles, files) ou **associatives** (tables de hachage). Mais le monde réel n'est pas toujours linéaire :

- Comment représenter l'arborescence de dossiers de votre ordinateur ou une suite de questions « oui / non » qui classent un e-mail en spam ou légitime ? Avec un **arbre (*tree*)**, une structure **hiérarchique**.
- Comment représenter un réseau routier, un réseau social, des dépendances entre étapes d'un pipeline ML ou les connexions entre neurones ? Avec un **graphe (*graph*)**, une structure capable de modéliser **n'importe quel réseau de relations** (y compris des boucles ou plusieurs chemins entre deux points).

En Machine Learning, ces deux structures sont absolument centrales : les **arbres de décision** (et Random Forest / XGBoost) sont littéralement des arbres, et les **réseaux de neurones** ainsi que les **pipelines de données** sont exécutés comme des **graphes orientés acycliques (DAG)**.

---

## 2. Explication structurée

### 1. Les arbres (*Trees*)

Un **arbre** est un ensemble de **nœuds** (*nodes*) reliés par des **arêtes** (*edges*) organisés de manière hiérarchique, **sans cycle**, avec un nœud unique au sommet : la **racine** (*root*).

```text
          [ Racine ]            <-- profondeur 0
          /        \
   [ Enfant G ]  [ Enfant D ]   <-- profondeur 1 (nœuds internes)
      /    \            \
 [Feuille][Feuille]  [Feuille]  <-- profondeur 2 (feuilles : aucun enfant)
```

Vocabulaire essentiel :
- **Racine (*root*)** : nœud de départ (sans parent).
- **Parent / Enfant (*parent / child*)** : relation directe entre deux nœuds reliés.
- **Feuille (*leaf*)** : nœud sans enfant (dans un arbre de décision ML, c'est la feuille qui porte la prédiction finale).
- **Hauteur (*height*)** : longueur du plus long chemin de la racine à une feuille. Pour un arbre binaire **équilibré** de $n$ nœuds, la hauteur est $O(\log n)$ ; pour un arbre dégénéré (en ligne), elle atteint $O(n)$.

Variantes très utilisées :
- **Arbre binaire** : chaque nœud a au plus 2 enfants (gauche et droite).
- **Arbre binaire de recherche (BST)** : tous les éléments à gauche sont plus petits que le nœud, tous ceux à droite sont plus grands (recherche en $O(\log n)$ si l'arbre reste équilibré).
- **Tas (*Heap*)** : arbre binaire utilisé pour les files de priorité (en Python : module `heapq`), permettant de récupérer le minimum ou les *top-k* prédictions efficacement.

### 2. Les graphes (*Graphs*)

Un **graphe** $G = (V, E)$ est constitué d'un ensemble de **sommets** (*vertices*, $V$) et d'un ensemble d'**arêtes** (*edges*, $E$) reliant des paires de sommets. *(Note : un arbre est en fait un cas particulier de graphe connexe et sans cycle.)*

Caractéristiques principales d'un graphe :
- **Non orienté** (relation symétrique : « amis sur un réseau social ») vs **orienté (*directed*)** (relation à sens unique : « l'étape A doit s'exécuter avant l'étape B »).
- **Non pondéré** vs **pondéré (*weighted*)** (chaque arête porte un coût, une distance ou un poids synaptique).
- **Cyclique** vs **acyclique** : un **DAG** (*Directed Acyclic Graph*) est un graphe orienté sans cycle — c'est le modèle standard des graphes de calcul (PyTorch autograd) et des orchestrateurs de pipelines ML.

### Représentation en mémoire

| Représentation | Principe | Mémoire | Idéal quand… |
| :--- | :--- | :--- | :--- |
| **Liste d'adjacence** | `dict[node, list[neighbor]]` : pour chaque sommet, liste de ses voisins | $O(\|V\| + \|E\|)$ | Graphe **creux** (peu d'arêtes par rapport à $\|V\|^2$) — **cas le plus courant**. |
| **Matrice d'adjacence** | Matrice $\|V\| \times \|V\|$ où `M[u][v]` indique l'arête (ou son poids) | $O(\|V\|^2)$ | Graphe **dense** ou besoin de tester `u -> v` en $O(1)$ / calculs matriciels. |

### Les deux algorithmes de parcours fondamentaux

Pour explorer un graphe ou un arbre de $|V|$ sommets et $|E|$ arêtes (les deux s'exécutent en **$O(|V| + |E|)$** avec une liste d'adjacence) :

1. **Parcours en largeur — BFS (*Breadth-First Search*)** : explore niveau par niveau à l'aide d'une **file (FIFO, `deque`)**. Garantit de trouver le **plus court chemin** en nombre d'arêtes dans un graphe non pondéré.
2. **Parcours en profondeur — DFS (*Depth-First Search*)** : descend le plus loin possible dans une branche avant de revenir en arrière, à l'aide d'une **pile (LIFO)** ou de la **récursion**. Très utilisé pour détecter des cycles, faire un tri topologique (ordre d'exécution d'un DAG) ou explorer un arbre de décision.

---

## 3. Pratique / Code

Le script [`exercises/trees_and_graphs_demo.py`](exercises/trees_and_graphs_demo.py) illustre d'abord un **arbre de décision binaire** minimal, puis les parcours **BFS** et **DFS** sur un graphe de dépendances de pipeline ML représenté par une liste d'adjacence.

```python
def bfs_shortest_path(graph: dict[str, list[str]], start: str, goal: str) -> list[str]:
    """Parcours en largeur (BFS) : trouve un plus court chemin en nombre d'arêtes."""
    queue: deque[list[str]] = deque([[start]])
    visited: set[str] = {start}

    while queue:
        path = queue.popleft()
        node = path[-1]
        if node == goal:
            return path
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(path + [neighbor])
    return []


def dfs_traversal(graph: dict[str, list[str]], start: str) -> list[str]:
    """Parcours en profondeur (DFS itératif avec pile)."""
    stack: list[str] = [start]
    visited: set[str] = set()
    order: list[str] = []

    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            order.append(node)
            for neighbor in reversed(graph.get(node, [])):
                if neighbor not in visited:
                    stack.append(neighbor)
    return order
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/06_trees_and_graphs/exercises/trees_and_graphs_demo.py"
```

Sortie réelle vérifiée :

```text
=== 1. Arbre de décision binaire ===
  Email 1 {'num_links': 1.0, 'has_urgent_word': 1.0} -> legitime
  Email 2 {'num_links': 5.0, 'has_urgent_word': 1.0} -> spam

=== 2. Parcours de graphe (liste d'adjacence) ===
  Plus court chemin BFS (raw_data -> evaluate) : ['raw_data', 'clean', 'features', 'train', 'evaluate']
  Ordre de visite DFS depuis raw_data          : ['raw_data', 'clean', 'features', 'train', 'evaluate', 'split', 'audit', 'report']
```

**Ce qu'il faut remarquer :**
- Dans l'arbre de décision, la prédiction suit un chemin unique de la racine vers une feuille : la complexité d'inférence est proportionnelle à la **profondeur** de l'arbre (`max_depth`).
- Dans le graphe du pipeline, l'ensemble `visited` évite de revisiter `train` deux fois (bien qu'il soit accessible depuis `features` et depuis `split`) et empêche toute boucle infinie si un graphe contient des cycles.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier l'ensemble `visited` dans un graphe** | Dès qu'un graphe contient un cycle, BFS ou DFS tourne en boucle infinie (ou explose en temps). | Toujours maintenir un `set` de nœuds visités (et marquer comme visité dès l'insertion dans la file pour BFS). |
| **Utiliser BFS pour un plus court chemin pondéré** | BFS minimise le *nombre d'arêtes*, pas la somme des poids : il renvoie un mauvais chemin si les arêtes ont des coûts différents. | Utiliser l'algorithme de **Dijkstra** (poids positifs) ou Bellman-Ford pour les graphes pondérés. |
| **Utiliser une matrice d'adjacence sur un grand graphe creux** | Pour 100 000 sommets, une matrice dense nécessite $10^{10}$ cases (des dizaines de Go de RAM) alors que la majorité vaut 0. | Privilégier la **liste d'adjacence** (ou une matrice creuse *sparse* en calcul scientifique). |
| **DFS récursif sur un graphe profond en Python** | Python limite la profondeur de récursion par défaut (souvent 1 000) et lève `RecursionError`. | Utiliser un **DFS itératif avec une pile explicite** dès que la profondeur peut être importante. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence structurelle fondamentale entre un **arbre** et un **graphe** ?
2. Pourquoi utilise-t-on une **file (FIFO)** pour BFS et une **pile (LIFO)** pour DFS ?
3. Donne deux exemples concrets d'utilisation des arbres ou des graphes en Machine Learning.

### Mini-exercice pratique

Dans [`exercises/trees_and_graphs_demo.py`](exercises/trees_and_graphs_demo.py) :
1. Ajoute une arête `"raw_data" -> "train"` (un raccourci direct) dans `pipeline_graph`, puis relance `bfs_shortest_path(pipeline_graph, "raw_data", "evaluate")`. Vérifie que BFS trouve bien le nouveau chemin plus court.
2. Écris une fonction `tree_depth(node: Optional[DecisionNode]) -> int` qui renvoie la hauteur (profondeur maximale) de l'arbre de décision `tree`.

---

## 6. À retenir

- Un **arbre** est une structure hiérarchique sans cycle (racine, nœuds internes, feuilles) ; sa hauteur conditionne l'efficacité des opérations ($O(\log n)$ s'il est équilibré).
- Un **graphe** $G = (V, E)$ modélise des réseaux arbitraires (orientés ou non, pondérés ou non, avec ou sans cycles).
- La **liste d'adjacence** ($O(|V| + |E|)$) est la représentation par défaut des graphes creux.
- **BFS** (file) explore par niveaux et trouve le plus court chemin non pondéré ; **DFS** (pile/récursion) explore en profondeur. Les deux s'exécutent en $O(|V| + |E|)$.
- En ML, arbres et graphes sont omniprésents : **arbres de décision**, **forêts aléatoires**, **DAGs de calcul** (rétropropagation) et **graphes de pipelines**.

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Chapitre 12 (« Binary Search Trees ») et Chapitre 20 (« Elementary Graph Algorithms » : BFS, DFS).
- Robert Sedgewick & Kevin Wayne, *Algorithms* (4e éd.) — Chapitre 4 (« Graphs »).
- Documentation officielle Python — module `heapq` (tas binaire / file de priorité) : https://docs.python.org/3/library/heapq.html
