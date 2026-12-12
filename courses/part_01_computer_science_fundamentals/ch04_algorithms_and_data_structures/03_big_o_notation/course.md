# 4.3. Notation Big O

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.3. Notation Big O` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imaginez que vous comparez deux algorithmes dont le nombre d'opérations en fonction de la taille des données $n$ est :
- Algorithme A : $3n + 50$ opérations.
- Algorithme B : $0{,}5\,n^2$ opérations.

Pour $n = 5$, l'algorithme B fait $12{,}5$ opérations contre $65$ pour A : B semble meilleur. Mais dès $n = 10\,000$, A fait $30\,050$ opérations tandis que B en fait **50 millions** !

La **notation Big O** (prononcée « grand O ») sert à capturer cette **tendance de croissance à grande échelle** (*comportement asymptotique*). Elle met de côté les détails secondaires (les constantes multiplicatives comme $3$ ou $0{,}5$, et les petits termes comme $+ 50$) pour ne garder que le **terme dominant** qui décide si votre programme tiendra la charge quand les données grandissent : ici $O(n)$ contre $O(n^2)$.

---

## 2. Explication structurée

### Définition formelle (sans détour inutile)

Dire qu'une fonction $f(n)$ est en $O(g(n))$ signifie qu'il existe deux constantes positives $c > 0$ et $n_0 \ge 0$ telles que, pour tout $n \ge n_0$ :

$$0 \le f(n) \le c \cdot g(n)$$

En clair : **à partir d'une certaine taille $n_0$, $f(n)$ ne grandit pas plus vite que $g(n)$, à un facteur constant près.** Big O exprime donc une **borne supérieure asymptotique**.

*(Pour être précis : dans la littérature académique comme CLRS, on utilise aussi $\Omega$ pour la borne inférieure et $\Theta$ pour une borne serrée. En ingénierie au quotidien, on emploie le plus souvent $O(\cdot)$ pour décrire la borne supérieure du pire cas.)*

### Les règles pratiques de simplification

Pour déterminer la complexité Big O d'un bloc de code :
1. **Supprimer les constantes multiplicatives** : $O(5n) \rightarrow O(n)$ et $O(n / 2) \rightarrow O(n)$.
2. **Garder uniquement le terme dominant** : $O(n^2 + 10n + 100) \rightarrow O(n^2)$.
3. **Boucles successives → on additionne** : une boucle de $n$ suivie d'une boucle de $m$ donne $O(n + m)$ (attention à ne pas confondre deux variables différentes $n$ et $m$).
4. **Boucles imbriquées → on multiplie** : une boucle de $n$ contenant une boucle de $m$ donne $O(n \cdot m)$ (et $O(n^2)$ si $m = n$).

### Les principales classes de complexité

Classées de la plus rapide (meilleure passage à l'échelle) à la plus lente :

| Notation | Nom | Exemple classique | Exemple en ML / Data |
| :--- | :--- | :--- | :--- |
| $O(1)$ | Constante | Accès `arr[i]`, recherche dans un `dict` (moyenne) | Accès à un hyperparamètre ou à un embedding par indice |
| $O(\log n)$ | Logarithmique | Recherche dichotomique sur tableau trié | Traversée d'un arbre de décision équilibré |
| $O(n)$ | Linéaire | Somme d'une liste, recherche linéaire | Calcul d'une moyenne, normalisation d'une colonne |
| $O(n \log n)$ | Linéarithmique | Tri fusion (*Merge Sort*), Timsort (`sorted()` en Python) | Tri de prédictions pour calculer une courbe ROC-AUC |
| $O(n^2)$ | Quadratique | Double boucle sur toutes les paires, tri par insertion | Matrice de distances entre $n$ points, *self-attention* standard sur $n$ tokens |
| $O(2^n)$ | Exponentielle | Exploration de tous les sous-ensembles | Sélection exhaustive de sous-ensembles de *features* |
| $O(n!)$ | Factorielle | Génération de toutes les permutations | Voyageur de commerce exact par force brute |

```text
Croissance (du plus lent à croître au plus explosif) :
O(1) < O(log n) < O(n) < O(n log n) < O(n^2) < O(2^n) < O(n!)
```

### Le cas particulier de la complexité amortie

Certaines opérations sont très rapides la plupart du temps, mais occasionnellement plus coûteuses. Exemple : `list.append(x)` en Python. La plupart du temps, elle s'exécute en $O(1)$, mais lorsque le tableau interne est plein, Python alloue un bloc plus grand et recopie les éléments en $O(n)$. Comme ces redimensionnements deviennent de plus en plus rares (croissance géométrique de la capacité), le coût moyen par insertion sur une longue séquence reste **$O(1)$ amorti**.

---

## 3. Pratique / Code

Le script [`exercises/big_o_growth_demo.py`](exercises/big_o_growth_demo.py) compare l'évolution théorique des classes Big O et compte les opérations réelles sur quatre fonctions Python simples ($O(1)$, $O(\log n)$, $O(n)$, $O(n^2)$).

```python
def constant_op(data: Sequence[int]) -> int:
    """O(1) : accès direct au dernier élément."""
    return data[-1]


def logarithmic_steps(n: int) -> int:
    """O(log n) : nombre de divisions par 2 avant d'atteindre 1."""
    steps = 0
    value = n
    while value > 1:
        value //= 2
        steps += 1
    return steps


def linear_sum(data: Sequence[int]) -> tuple[int, int]:
    """O(n) : parcourt chaque élément une fois et compte les opérations."""
    total = 0
    steps = 0
    for x in data:
        total += x
        steps += 1
    return total, steps


def quadratic_pairs(data: Sequence[int]) -> int:
    """O(n^2) : compte le nombre de paires (i, j) avec i < j."""
    steps = 0
    n = len(data)
    for i in range(n):
        for j in range(i + 1, n):
            steps += 1
    return steps
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/03_big_o_notation/exercises/big_o_growth_demo.py"
```

Sortie réelle vérifiée :

```text
=== Croissance théorique (nombre d'opérations approximatif) ===
       n |   O(1) |   O(log n) |     O(n) |   O(n log n) |       O(n^2)
----------------------------------------------------------------------
      10 |      1 |        3.3 |       10 |           33 |          100
     100 |      1 |        6.6 |      100 |          664 |        10000
    1000 |      1 |       10.0 |     1000 |         9965 |      1000000
   10000 |      1 |       13.3 |    10000 |       132877 |    100000000

=== Comptage réel sur des fonctions Python (n = 1000) ===
O(1)     -> 1 accès direct
O(log n) -> 9 divisions
O(n)     -> 1000 additions
O(n^2)   -> 499500 comparaisons de paires (n*(n-1)/2)
```

**Point important sur `quadratic_pairs` :**
Même si la boucle interne commence à `i + 1` (ce qui divise le nombre d'opérations par 2 : $\frac{n(n-1)}{2} = 499\,500$ au lieu de $1\,000\,000$), le facteur $\frac{1}{2}$ est une constante multiplicative. La complexité reste donc **$O(n^2)$**.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Croire que les constantes ne comptent jamais** | En pratique, $1000\,n$ peut être plus lent que $n \log n$ pour les tailles d'entrée réelles (ex. Python pur vs C/NumPy). | Utiliser Big O pour filtrer les mauvais algorithmes, puis **profiler** sur les vraies tailles de données. |
| **Tout réduire à une seule variable $n$** | En ML, la complexité dépend souvent de plusieurs dimensions : nombre d'exemples $N$, nombre de *features* $D$, nombre de classes $K$. | Nommer explicitement chaque dimension (ex. $O(N \cdot D)$ pour un produit matrice-vecteur). |
| **Oublier la complexité cachée des fonctions intégrées** | Écrire `x in my_list` dans une boucle `for` crée un algorithme $O(n^2)$ déguisé en une seule boucle ! | Connaître la complexité des opérations standard de Python (`in` sur `list` = $O(n)$, sur `set`/`dict` = $O(1)$ en moyenne). |
| **Confondre $O(\cdot)$ et « pire cas »** | Big O est un outil mathématique de borne supérieure : on peut exprimer un meilleur cas, un cas moyen ou un pire cas en Big O. | Préciser de quel cas on parle (ex. « $O(1)$ en moyenne, $O(n)$ dans le pire cas »). |

---

## 5. Vérification

### Questions de compréhension

1. Simplifie les expressions suivantes en notation Big O :
   - $4n^2 + 300n + 20$
   - $n \log n + 50n$
   - Une boucle de $A$ itérations contenant une boucle de $B$ itérations.
2. Pourquoi le code suivant a-t-il une complexité temporelle de $O(n^2)$ alors qu'il ne contient qu'une seule boucle `for` visible ?
   ```python
   common = [x for x in list_a if x in list_b]  # len(list_a) == len(list_b) == n
   ```
3. Comment modifier cette ligne en Python pour la ramener à $O(n)$ en moyenne ?

### Mini-exercice pratique

Ajoute une fonction `n_log_n_sort_demo(data)` dans [`exercises/big_o_growth_demo.py`](exercises/big_o_growth_demo.py) qui mesure le temps de `sorted()` sur des listes mélangées (`random.sample`) de tailles `10_000`, `100_000` et `500_000`, et compare le ratio de temps obtenu avec le ratio théorique $\frac{n_2 \log_2 n_2}{n_1 \log_2 n_1}$.

---

## 6. À retenir

- La **notation Big O** décrit comment le coût (temps ou mémoire) d'un algorithme croît lorsque la taille de l'entrée devient grande.
- On ignore les **constantes multiplicatives** et les **termes d'ordre inférieur** pour ne garder que le terme dominant.
- Connaître l'ordre de croissance $O(1) < O(\log n) < O(n) < O(n \log n) < O(n^2) < O(2^n)$ permet d'anticiper rapidement si une approche passera à l'échelle.
- En Machine Learning, on exprime souvent la complexité avec plusieurs variables ($N$ exemples, $D$ features, $L$ longueur de séquence).
- Big O guide l'architecture algorithmique, mais les **constantes réelles** (vectorisation NumPy, cache CPU) restent décisives et doivent être mesurées.

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Chapitre 3 (« Characterizing Running Times »).
- Python Wiki officiel — *TimeComplexity* (complexité des opérations sur `list`, `dict`, `set`, `deque`) : https://wiki.python.org/moin/TimeComplexity
