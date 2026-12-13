# 3.35. Itérateurs, générateurs (`yield`) et gestion de la mémoire sur de gros volumes

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3G : Python idiomatique
- **Point du sommaire** : `3.35. Itérateurs, générateurs (`yield`) et gestion de la mémoire sur de gros volumes` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imagine que tu doives prétraiter un fichier de logs ou un dataset de **40 Go** sur une machine disposant de **16 Go de RAM**. Si tu écris `lines = open("data.csv").readlines()`, Python tente de charger l'intégralité du fichier en mémoire vive : ton programme plante avec une `MemoryError` (ou fait saturer le système).

Pourtant, pour nettoyer des lignes, calculer une moyenne ou alimenter un modèle par mini-lots (*mini-batches*), tu n'as **pas besoin** d'avoir les 40 Go simultanément en mémoire : il suffit de traiter **un élément (ou un lot) à la fois**, puis de passer au suivant.

C'est exactement ce que permettent les **itérateurs** et les **générateurs (`yield`)** : produire les données **à la demande** (*lazy evaluation*, évaluation paresseuse), avec une empreinte mémoire constante $O(1)$ (ou $O(\text{batch\_size})$).

---

## 2. Explication structurée

### Itérable vs Itérateur : le protocole d'itération

En Python, une boucle `for x in obj:` repose sur deux méthodes spéciales :

- **Itérable (*iterable*)** : un objet qui sait produire un itérateur via `iter(obj)` (implémente `__iter__`). Exemples : `list`, `dict`, `str`, `range`, fichier ouvert. On peut généralement le parcourir **plusieurs fois**.
- **Itérateur (*iterator*)** : un objet qui représente un flux en cours de lecture. Il implémente `__iter__` (qui retourne `self`) et `__next__` (qui retourne l'élément suivant ou lève `StopIteration` quand il n'y a plus rien). Un itérateur est **à usage unique** (il s'épuise).

```text
Itérable (ex. list) --iter()--> Itérateur --next()--> élém. 1 --next()--> élém. 2 --next()--> StopIteration
```

### Fonctions génératrices (`yield`)

Écrire une classe itérateur à la main (`__iter__` + `__next__` + gestion manuelle de l'état) est fastidieux. Python fournit le mot-clé **`yield`** : dès qu'une fonction contient `yield`, son appel ne lance pas le corps immédiatement, mais retourne un **objet générateur** (qui implémente automatiquement le protocole d'itérateur).

À chaque `next(gen)` :
1. La fonction s'exécute jusqu'au prochain `yield valeur`.
2. Elle **met son exécution en pause** en conservant toutes ses variables locales et sa position.
3. Elle renvoie `valeur` à l'appelant.
4. Lors du `next()` suivant, elle reprend exactement là où elle s'était arrêtée.

```python
def count_up_to(limit: int):
    current = 0
    while current < limit:
        yield current
        current += 1
```

### Expressions génératrices vs compréhensions de listes

```python
# Compréhension de liste : alloue 1 million d'entiers en RAM immédiatement
squares_list = [i * i for i in range(1_000_000)]

# Expression génératrice : ne stocke que l'état d'itération et la logique de calcul (~200 octets)
squares_gen = (i * i for i in range(1_000_000))
```

On peut passer directement une expression génératrice à des fonctions comme `sum()`, `min()`, `max()`, `any()` ou `all()` sans parenthèses doubles : `sum(i * i for i in range(1_000_000))`.

### Pipelines en streaming et délégation (`yield from`)

La vraie puissance des générateurs en ingénierie ML apparaît lorsqu'on les **chaîne** :

```text
[ Fichier / Flux ] --yield--> [ Nettoyage ] --yield--> [ Filtrage ] --yield--> [ Mini-batches ] --yield--> [ Modèle ]
```

Aucun maillon ne matérialise le dataset entier en mémoire. De plus :
- **`yield from sous_iterable`** délègue proprement la production d'éléments à un autre itérable ou générateur (évite une boucle `for x in sub: yield x`).
- Le module standard **`itertools`** (`islice`, `chain`, `groupby`, et `batched` depuis Python 3.12) fournit des briques optimisées en C pour manipuler ces flux.

---

## 3. Pratique / Code

Le script complet se trouve dans [`exercises/generators_memory_demo.py`](exercises/generators_memory_demo.py). Il compare la consommation mémoire réelle (mesurée via `tracemalloc`) entre une approche matérialisée en liste et un pipeline de générateurs sur 100 000 mesures simulées, et montre le découpage en mini-batches.

```python
from collections.abc import Iterator


def stream_sensor_readings(n_samples: int) -> Iterator[tuple[int, float]]:
    """Simule un flux de mesures de capteurs générées à la volée."""
    for sample_id in range(n_samples):
        value = -1.0 if sample_id % 10 == 0 else (sample_id % 100) * 0.5
        yield sample_id, value


def filter_valid_readings(
    readings: Iterator[tuple[int, float]],
) -> Iterator[tuple[int, float]]:
    """Filtre les mesures invalides sans stocker le flux en mémoire."""
    for sample_id, value in readings:
        if value >= 0.0:
            yield sample_id, value


def batch_iterator(
    items: Iterator[tuple[int, float]], batch_size: int
) -> Iterator[list[tuple[int, float]]]:
    """Regroupe un flux d'éléments en mini-lots (mini-batches) de taille fixe."""
    batch: list[tuple[int, float]] = []
    for item in items:
        batch.append(item)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/35_iterators_and_generators/exercises/generators_memory_demo.py"
```

Sortie vérifiée :

```text
Résultat identique : True (somme = 2,250,000.0)
Pic mémoire (liste matérialisée) : 13,028.7 Ko
Pic mémoire (pipeline générateur): 0.8 Ko

Mini-batches générés (taille 3) : [[(1, 0.5), (2, 1.0), (3, 1.5)], [(4, 2.0), (5, 2.5), (6, 3.0)], [(7, 3.5)]]
Deuxième lecture du même générateur : []
```

**Observation clé** : pour le même résultat exact, le pipeline générateur consomme **0,8 Ko** au lieu de **13 Mo** (~16 000 fois moins de mémoire), et cette empreinte resterait constante même avec 100 millions d'échantillons.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Relire un générateur épuisé** | Un générateur ne se réinitialise pas : une deuxième boucle ou un second `sum(gen)` retourne silencieusement vide/`0`. | Ré-instancier le générateur à chaque passe (ex. à chaque époque d'entraînement) ou encapsuler sa création dans une classe itérable (`__iter__`). |
| **Appeler `len(gen)` ou `gen[0]`** | Un générateur ne connaît pas sa taille à l'avance et n'autorise pas l'accès aléatoire (`TypeError`). | Utiliser `itertools.islice(gen, k)` pour prélever un aperçu, ou matérialiser uniquement si la taille tient en RAM. |
| **Matérialiser trop tôt avec `list(gen)`** | Annule immédiatement tout le bénéfice mémoire du streaming. | Garder le flux paresseux jusqu'au consommateur final (agrégation, écriture disque ou mini-batch). |
| **Erreurs différées au moment de la consommation** | Une exception dans une fonction génératrice ne se déclenche pas à l'appel `g = ma_fonc()`, mais seulement au premier `next(g)`. | Tester les pipelines générateurs en les consommant explicitement (ex. avec `itertools.islice`) dans les tests unitaires. |
| **Ignorer le compromis mémoire vs réutilisation** | Un générateur économise la RAM, mais recalcule tout si on doit parcourir les données plusieurs fois (ex. sur plusieurs époques ML). | Pour les petits datasets qui tiennent en RAM, matérialiser (ou mettre en cache) est souvent plus rapide. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence fondamentale entre un **itérable** (comme `list`) et un **itérateur** (comme un générateur) ?
2. Pourquoi la dernière ligne du script affiche-t-elle `Deuxième lecture du même générateur : []` ?
3. Comment ferais-tu pour alimenter une boucle d'entraînement de 5 époques à partir d'une fonction génératrice `load_batches(path, batch_size)` ?

### Mini-exercice pratique

Dans [`exercises/generators_memory_demo.py`](exercises/generators_memory_demo.py) :
1. Écris une fonction génératrice `normalize_readings(readings, scale=50.0)` qui divise chaque `value` par `scale` à la volée, puis insère-la dans `lazy_sum()`.
2. Utilise `itertools.islice` pour afficher uniquement les **2 premiers mini-batches** d'un flux de `100_000` éléments sans jamais consommer le reste du flux.

---

## 6. À retenir

- Le protocole d'itération repose sur `__iter__` (itérable) et `__next__` / `StopIteration` (itérateur).
- Une fonction contenant `yield` est une **fonction génératrice** : elle suspend son exécution à chaque valeur produite et conserve son état local.
- Les **expressions génératrices** `(expr for x in it)` offrent la même concision que les compréhensions de listes avec une mémoire constante $O(1)$.
- Chaîner des générateurs permet de construire des **pipelines de données en streaming** capables de traiter des fichiers bien plus grands que la RAM disponible.
- Un générateur est **à usage unique** et ne supporte ni `len()` ni l'indexation : c'est le compromis principal face à une `list`.

---

## Références

- Documentation officielle Python 3 — *Iterator Types* : https://docs.python.org/3/library/stdtypes.html#iterator-types
- Documentation officielle Python 3 — *Functional Programming HOWTO (Iterators & Generators)* : https://docs.python.org/3/howto/functional.html
- Documentation officielle Python 3 — *`itertools` — Functions creating iterators for efficient looping* : https://docs.python.org/3/library/itertools.html
- PEP 255 — *Simple Generators* : https://peps.python.org/pep-0255/
