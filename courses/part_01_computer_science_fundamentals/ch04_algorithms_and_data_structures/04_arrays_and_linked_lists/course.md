# 4.4. Tableaux et listes chaînées

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.4. Tableaux et listes chaînées` (`sources/table_of_contents.md`)

---

## 1. Intuition

Pour stocker une séquence d'éléments en mémoire vive (RAM), il existe deux organisations fondamentales aux compromis opposés :

- **Le tableau (*array*)** place tous les éléments dans un **bloc contigu** d'adresses mémoire. Pour lire l'élément d'indice `500`, le processeur calcule directement son adresse (`adresse_base + 500 * taille_element`) sans parcourir les 499 éléments précédents. En revanche, insérer un élément au début oblige à décaler tous les éléments suivants d'une position en mémoire.
- **La liste chaînée (*linked list*)** alloue chaque élément dans un **nœud indépendant** placé n'importe où en mémoire, qui stocke la donnée **et** l'adresse mémoire (pointeur) du nœud suivant. Insérer un nœud en tête ne demande qu'une mise à jour de pointeur, sans déplacer les autres éléments. En revanche, atteindre l'élément d'indice `500` impose de suivre séquentiellement 500 pointeurs depuis la tête de liste.

Ces deux structures illustrent le compromis central entre **accès direct en mémoire contiguë** (tableaux) et **insertions locales par redirection de pointeurs** (listes chaînées).

---

## 2. Explication structurée

### Le tableau (*Array*) et le tableau dynamique (*Dynamic Array*)

Un **tableau** stocke ses éléments dans un bloc contigu en mémoire :

```text
Tableau en mémoire contiguë :
Indice :   0      1      2      3
        +------+------+------+------+
Valeur :|  10  |  20  |  30  |  40  |
        +------+------+------+------+
Adresse:  1000   1008   1016   1024   --> adresse(i) = base + i * taille_element
```

Grâce à cette formule arithmétique directe, l'accès à `arr[i]` se fait en **$O(1)$**.

En Python, le type `list` n'est **pas** une liste chaînée : c'est un **tableau dynamique** (un tableau contigu de pointeurs vers des objets Python qui se redimensionne automatiquement lorsqu'il est plein). C'est pourquoi :
- `my_list[i]` est en **$O(1)$** ;
- `my_list.append(x)` est en **$O(1)$ amorti** ;
- `my_list.insert(0, x)` ou `my_list.pop(0)` est en **$O(n)$** (tous les éléments suivants doivent être décalés).

### La liste chaînée (*Linked List*)

Une **liste simplement chaînée** est composée de **nœuds** dispersés en mémoire, chacun contenant une valeur et une référence (`next`) vers le nœud suivant :

```text
head
 |
 v
+----+----+     +----+----+     +----+----+
| 30 |  *------>| 20 |  *------>| 10 |None|
+----+----+     +----+----+     +----+----+
```

*(Dans une **liste doublement chaînée**, chaque nœud possède en plus un pointeur `prev` vers le nœud précédent, ce qui permet de la parcourir dans les deux sens et de supprimer un nœud connu en $O(1)$.)*

### Comparaison des complexités

| Opération | Tableau dynamique (`list` Python) | Liste simplement chaînée |
| :--- | :--- | :--- |
| Accès par indice `get(i)` | **$O(1)$** | $O(n)$ |
| Recherche d'une valeur (non triée) | $O(n)$ | $O(n)$ |
| Insertion en tête (`prepend`) | $O(n)$ | **$O(1)$** |
| Insertion en fin (`append`) | **$O(1)$ amorti** | $O(n)$ (ou **$O(1)$** avec pointeur `tail`) |
| Suppression au milieu (nœud connu) | $O(n)$ (décalage) | $O(1)$ (si on a le nœud précédent) |
| Surcoût mémoire par élément | Faible (un peu de capacité réservée) | Plus élevé (stockage des pointeurs + objets nœuds) |
| **Localité du cache CPU** | **Excellente** (blocs contigus) | **Mauvaise** (nœuds dispersés en RAM) |

### Pourquoi les tableaux dominent en Machine Learning

En ML (NumPy, PyTorch, TensorFlow), les vecteurs, matrices et tenseurs sont stockés sous forme de **tableaux contigus typés** (par ex. `float32` sur 4 octets contigus). Cette contiguïté permet :
1. Une **localité spatiale** optimale pour le cache CPU (*cache hits*).
2. La **vectorisation SIMD** et le calcul massivement parallèle sur **GPU**, impossibles à exploiter efficacement sur des listes chaînées dont les éléments sont éparpillés en mémoire.

---

## 3. Pratique / Code

Le script [`exercises/array_vs_linked_list.py`](exercises/array_vs_linked_list.py) implémente une liste simplement chaînée minimale (`SinglyLinkedList`) et compare ses performances avec le tableau dynamique natif `list` de Python pour les insertions en tête et les accès par indice.

```python
@dataclass
class Node:
    """Noeud d'une liste simplement chaînée."""

    value: int
    next: Optional[Node] = None


class SinglyLinkedList:
    """Liste simplement chaînée avec pointeur vers la tête."""

    def __init__(self) -> None:
        self.head: Optional[Node] = None
        self.size: int = 0

    def prepend(self, value: int) -> None:
        """Insertion en tête en O(1)."""
        self.head = Node(value=value, next=self.head)
        self.size += 1

    def get(self, index: int) -> int:
        """Accès par indice en O(n) : nécessite de suivre les pointeurs."""
        if index < 0 or index >= self.size:
            raise IndexError("Indice hors limites")
        current = self.head
        for _ in range(index):
            assert current is not None
            current = current.next
        assert current is not None
        return current.value
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/04_arrays_and_linked_lists/exercises/array_vs_linked_list.py"
```

Sortie réelle vérifiée (les temps exacts varient selon la machine) :

```text
Contenu de la liste chaînée après prepend(10, 20, 30) : [30, 20, 10]
Accès à l'indice 1 : 20

Insertions en tête (10000 éléments) :
  - list.insert(0, x)  :   29.65 ms
  - LinkedList.prepend :    8.17 ms
1 000 accès à l'indice central (5000) :
  - list[i]            :   0.110 ms
  - LinkedList.get(i)  :  128.66 ms
```

**Analyse du résultat :**
- Sur 10 000 insertions en tête, `list.insert(0, x)` décale les éléments à chaque fois ($O(n^2)$ au total) et devient nettement plus lent que `LinkedList.prepend` ($O(n)$ au total).
- À l'inverse, pour 1 000 lectures à l'indice `5000`, `list[i]` ($O(1)$) est plus de **1 000 fois plus rapide** que `LinkedList.get(i)` ($O(n)$).

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Croire que `list` en Python est une liste chaînée** | On utilise `list.insert(0, x)` ou `list.pop(0)` dans une boucle, ce qui dégrade la complexité en $O(n^2)$. | Utiliser `list` pour les accès par indice et `append`/`pop()` en fin ; utiliser `collections.deque` pour les ajouts/retraits en tête. |
| **Implémenter une liste chaînée à la main en Python en production** | Chaque nœud Python a un fort surcoût mémoire et de mauvaises performances cache. | Connaître son fonctionnement théorique (et savoir l'implémenter), mais privilégier `list`, `collections.deque`, `array.array` ou NumPy en production. |
| **Concaténer des tableaux dans une boucle (`res = res + [x]`)** | Recopie tout le tableau à chaque itération ($O(n^2)$ en temps et pics mémoire). | Utiliser `res.append(x)` (ou `extend`), ou pré-allouer un tableau NumPy si la taille finale est connue. |
| **Perdre le pointeur `head` lors d'un parcours** | Si l'on modifie directement `self.head = self.head.next` pendant une lecture, on détruit l'accès au début de la liste. | Toujours utiliser une variable curseur locale (`current = self.head`) pour parcourir une liste chaînée. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi l'accès par indice `arr[i]` dans un tableau est-il en $O(1)$, alors qu'il est en $O(n)$ dans une liste chaînée ?
2. Pourquoi les bibliothèques de Machine Learning (NumPy, PyTorch) stockent-elles les matrices sous forme de tableaux contigus plutôt que de listes chaînées ?
3. Dans quel cas précis `list.insert(0, x)` en Python pose-t-il un problème de performance, et par quelle structure standard le remplacer ?

### Mini-exercice pratique

Complète la classe `SinglyLinkedList` dans [`exercises/array_vs_linked_list.py`](exercises/array_vs_linked_list.py) en ajoutant deux méthodes :
1. `contains(self, target: int) -> bool` : renvoie `True` si `target` est présent dans la liste, `False` sinon.
2. `delete_first(self, target: int) -> bool` : supprime la première occurrence de `target` en mettant correctement à jour `head` (si c'est le premier nœud) ou `prev.next` et `self.size`, puis renvoie `True` si un nœud a été supprimé.

---

## 6. À retenir

- Un **tableau** stocke ses éléments de manière **contiguë** en mémoire : accès direct $O(1)$, excellente localité cache, mais insertions/suppressions en début ou au milieu en $O(n)$.
- En Python, `list` est un **tableau dynamique**, pas une liste chaînée.
- Une **liste chaînée** relie des nœuds par **pointeurs** : insertion en tête en $O(1)$, mais accès par indice en $O(n)$ et moins bonne localité cache.
- Le choix entre tableau et structure chaînée dépend du **profil d'opérations dominant** (lectures aléatoires vs ajouts/retraits aux extrémités).
- En calcul scientifique et Machine Learning, les **tableaux contigus typés** (NumPy, tenseurs) sont indispensables pour la vitesse CPU et GPU.

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Chapitre 10 (« Elementary Data Structures »).
- Documentation officielle Python — *Data Structures* (`list`) : https://docs.python.org/3/tutorial/datastructures.html
- Python Wiki officiel — *TimeComplexity* : https://wiki.python.org/moin/TimeComplexity
