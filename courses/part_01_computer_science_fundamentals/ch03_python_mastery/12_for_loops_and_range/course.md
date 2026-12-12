# 3.12. Boucles `for` et fonction `range()` : parcourir des séquences

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise)
- **Point du sommaire** : `3.12. Boucles for et fonction range() : parcourir des séquences` (`sources/table_of_contents.md`)

---

## 1. Intuition

En informatique et en Machine Learning, l'opération la plus fréquente consiste à appliquer le même traitement à **chaque élément d'une collection** : parcourir les lignes d'un dataset, calculer la perte sur chaque mini-lot (*mini-batch*), ou comparer une liste de prédictions à une liste d'étiquettes réelles.

Dans les langages de type C, la boucle `for` oblige souvent à gérer manuellement un indice numérique (`for (int i = 0; i < n; i++)`). En Python, la boucle `for` est une boucle **« pour chaque élément »** (*for-each*) : elle parcourt directement n'importe quel objet **itérable** (liste, tuple, chaîne de caractères, dictionnaire, fichier, `range`), ce qui rend le code plus concis et élimine toute une classe d'erreurs d'indices.

---

## 2. Explication structurée

### Syntaxe de base : itérer directement sur les éléments

```python
for element in iterable:
    # Traitement appliqué à chaque `element`
    ...
```

Ce qui est parcourable (*itérable*) en Python inclut notamment :
- Les séquences : `list`, `tuple`, `str`, `range` ;
- Les collections non ordonnées ou associatives : `set`, `dict` (parcourt les clés par défaut, `.values()` pour les valeurs, `.items()` pour les paires `(clé, valeur)`) ;
- Les fichiers ouverts (ligne par ligne, sans charger tout le fichier en mémoire).

### La fonction `range()` : générer des entiers à la demande

`range()` ne crée **pas** une liste complète en mémoire : elle retourne un objet paresseux (*lazy sequence*) qui calcule chaque entier au fur et à mesure. `range(1_000_000_000)` occupe donc un espace mémoire minuscule et constant $O(1)$.

| Appel | Valeurs générées | Remarque |
| :--- | :--- | :--- |
| `range(5)` | `0, 1, 2, 3, 4` | Début à `0` par défaut, borne de fin **exclue** (`stop`) |
| `range(2, 6)` | `2, 3, 4, 5` | `start=2` inclus, `stop=6` exclu |
| `range(0, 10, 3)` | `0, 3, 6, 9` | Pas `step=3` (utile pour découper en lots) |
| `range(5, 0, -1)` | `5, 4, 3, 2, 1` | Pas négatif pour compter à rebours |

### Les deux outils idiomatiques incontournables : `enumerate()` et `zip()`

Un réflexe hérité du C consiste à écrire `for i in range(len(items)):` pour récupérer à la fois l'indice et l'élément. En Python, il existe de meilleurs outils intégrés :

1. **`enumerate(iterable, start=0)`** : renvoie des paires `(indice, element)` propres et lisibles.
   ```python
   for epoch, loss in enumerate(losses, start=1):
       print(f"Époque {epoch} : {loss}")
   ```
2. **`zip(seq1, seq2, strict=True)`** : parcourt plusieurs séquences **en parallèle**. Depuis Python 3.10, l'argument `strict=True` lève une `ValueError` si les longueurs diffèrent (indispensable en ML pour ne jamais comparer silencieusement un `y_true` et un `y_pred` de tailles différentes).

```text
y_true : [ 1,   0,   1 ]
           |    |    |     <-- zip(y_true, y_pred, strict=True)
y_pred : [ 1,   0,   0 ]
```

---

## 3. Pratique / Code

Le script [`exercises/batch_metrics_loop.py`](exercises/batch_metrics_loop.py) illustre deux motifs fondamentaux en ML : le calcul d'une métrique d'exactitude avec `zip(..., strict=True)` et le découpage d'un jeu de données en mini-lots avec `range(0, n, batch_size)` et `enumerate()`.

```python
"""Parcours de séquences avec for, range(), enumerate() et zip()."""


def compute_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    """Calcule l'exactitude (accuracy) en parcourant deux listes en parallèle avec zip()."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true et y_pred doivent être non vides et de même taille.")

    correct = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        if truth == pred:
            correct += 1
    return correct / len(y_true)


def iter_mini_batches(dataset: list[float], batch_size: int) -> None:
    """Découpe une séquence en mini-lots à l'aide de range(start, stop, step)."""
    print(f"Découpage en mini-lots de taille {batch_size} :")
    for batch_idx, start in enumerate(range(0, len(dataset), batch_size), start=1):
        batch = dataset[start : start + batch_size]
        batch_mean = sum(batch) / len(batch)
        print(f"  Lot {batch_idx} (indices {start}..{start + len(batch) - 1}) : {batch} | moyenne={batch_mean:.2f}")


if __name__ == "__main__":
    y_true = [1, 0, 1, 1, 0, 1]
    y_pred = [1, 0, 0, 1, 0, 1]
    acc = compute_accuracy(y_true, y_pred)
    print(f"Exactitude sur {len(y_true)} exemples : {acc:.2%}\n")

    losses = [0.92, 0.85, 0.78, 0.64, 0.59, 0.52, 0.48]
    iter_mini_batches(losses, batch_size=3)
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/12_for_loops_and_range/exercises/batch_metrics_loop.py"
```

Sortie réelle vérifiée :

```text
Exactitude sur 6 exemples : 83.33%

Découpage en mini-lots de taille 3 :
  Lot 1 (indices 0..2) : [0.92, 0.85, 0.78] | moyenne=0.85
  Lot 2 (indices 3..5) : [0.64, 0.59, 0.52] | moyenne=0.58
  Lot 3 (indices 6..6) : [0.48] | moyenne=0.48
```

Notez que le découpage `dataset[start : start + batch_size]` gère proprement le dernier lot incomplet (1 élément au lieu de 3) sans jamais lever d'`IndexError`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Modifier une liste pendant qu'on la parcourt (`items.remove(x)`)** | Les indices se décalent : des éléments sont sautés silencieusement. | Construire une nouvelle liste filtrée (ou itérer sur une copie `items[:]`). |
| **Oublier que la borne `stop` de `range()` est exclue** | `range(1, 5)` s'arrête à `4`, provoquant une erreur d'une unité (*off-by-one*). | Se rappeler que `range(start, stop)` contient exactement `stop - start` éléments (pour `step=1`). |
| **Abuser de `for i in range(len(seq)):`** | Verbeux, moins lisible et incompatible avec les itérables sans longueur (générateurs, fichiers). | Itérer directement (`for x in seq:`), ou utiliser `enumerate(seq)` / `zip(a, b, strict=True)`. |
| **Oublier `strict=True` dans `zip()`** | Par défaut, `zip()` s'arrête silencieusement sur la plus courte séquence, masquant un bug d'alignement de données. | Passer `strict=True` (Python 3.10+) dès que les séquences doivent avoir la même taille. |
| **Convertir inutilement `range()` en `list(range(10_000_000))`** | Consomme des centaines de Mo de RAM sans raison. | Itérer directement sur l'objet `range`. |

---

## 5. Vérification

### Questions de compréhension

1. Quelles valeurs produit `list(range(10, 2, -2))` ?
2. Pourquoi `zip(y_true, y_pred, strict=True)` est-il plus sûr que `zip(y_true, y_pred)` pour évaluer un modèle de Machine Learning ?
3. Que se passe-t-il si l'on appelle `iter_mini_batches(losses, batch_size=0)` ? Quelle exception Python lève-t-il ?

### Mini-exercice pratique

Ajoute une fonction `compute_mae(y_true: list[float], y_pred: list[float]) -> float` dans [`exercises/batch_metrics_loop.py`](exercises/batch_metrics_loop.py) qui calcule l'erreur absolue moyenne (*Mean Absolute Error*) :
$$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
- Utilise une boucle `for` avec `zip(..., strict=True)`.
- Vérifie ton calcul sur `y_true = [3.0, 5.0, 2.5]` et `y_pred = [2.5, 5.5, 2.0]` (résultat attendu : `0.50`).

---

## 6. À retenir

- En Python, `for` parcourt directement les éléments de n'importe quel **itérable**, sans gérer d'indice manuellement.
- `range(start, stop, step)` génère des entiers paresseusement ($O(1)$ en mémoire) avec `start` inclus et `stop` **exclu**.
- Préférez **`enumerate()`** pour obtenir `(indice, élément)` et **`zip(..., strict=True)`** pour parcourir plusieurs séquences en parallèle en toute sécurité.
- Ne modifiez jamais la taille d'une liste pendant que vous itérez dessus : créez plutôt une nouvelle liste.

---

## Références

- Documentation officielle Python — *`for` Statements & The `range()` Function* : https://docs.python.org/3/tutorial/controlflow.html#for-statements
- Documentation officielle Python — *Built-in Functions (`enumerate`, `zip`, `range`)* : https://docs.python.org/3/library/functions.html
- PEP 618 — *Add Optional Length-Checking To `zip`* (`strict=True`) : https://peps.python.org/pep-0618/
