# 3.33. Outils d'itération essentiels (`enumerate`, `zip`, `sorted`, `any`, `all`, `map`, `filter`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3G : Python idiomatique
- **Point du sommaire** : `3.33. Outils d'itération essentiels (`enumerate`, `zip`, `sorted`, `any`, `all`, `map`, `filter`)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Lorsqu'on débute en Python (ou qu'on vient de C/Java), on a tendance à écrire des boucles pilotées par des indices numériques :

```python
for i in range(len(y_true)):
    if y_true[i] != y_pred[i]:
        ...
```

Ce style est verbeux, source d'erreurs d'indice (*off-by-one*, `IndexError`) et masque l'intention réelle du code. Python propose des **fonctions intégrées (*built-ins*)** pensées pour exprimer directement *ce que l'on veut faire* sur une ou plusieurs séquences : numéroter des éléments (`enumerate`), parcourir deux listes en parallèle (`zip`), trier selon un critère (`sorted`), vérifier une condition globale (`any`, `all`) ou transformer/filtrer un flux (`map`, `filter`).

En ingénierie Machine Learning, ces outils servent au quotidien : apparier étiquettes réelles et prédictions, classer des modèles selon une métrique, valider un lot de données avant l'entraînement ou inspecter les erreurs d'un classifieur.

---

## 2. Explication structurée

### Vue d'ensemble des 7 outils

| Fonction | Rôle principal | Type retourné | Évaluation paresseuse ? | Cas d'usage typique en ML |
| :--- | :--- | :--- | :--- | :--- |
| `enumerate(it, start=0)` | Associe un compteur à chaque élément | Itérateur de tuples `(index, valeur)` | Oui | Journaliser l'indice d'une époque ou d'un échantillon en erreur |
| `zip(*its, strict=False)` | Parcourt plusieurs itérables en parallèle | Itérateur de tuples | Oui | Apparier `(X, y)` ou `(y_true, y_pred)` |
| `sorted(it, key=..., reverse=False)` | Retourne une nouvelle liste triée | `list` | Non | Classer des expériences par score F1 puis latence |
| `any(it)` | `True` si **au moins un** élément est vrai | `bool` | Oui (court-circuit) | Détecter la présence d'un `NaN` ou d'une alerte |
| `all(it)` | `True` si **tous** les éléments sont vrais | `bool` | Oui (court-circuit) | Valider qu'un batch respecte un schéma (bornes, types) |
| `map(func, *its)` | Applique `func` à chaque élément | Itérateur | Oui | Convertir une colonne de chaînes (`map(float, raw)`) |
| `filter(func, it)` | Garde les éléments où `func(x)` est vrai | Itérateur | Oui | Écarter des valeurs invalides dans un flux |

### 1. `enumerate(iterable, start=0)`

Remplace le compteur manuel (`i = 0; ...; i += 1`) et `range(len(seq))`. Le paramètre `start` évite les `+ 1` répétés lors de l'affichage humain (par exemple numéroter les époques à partir de `1`).

```python
for epoch, loss in enumerate(losses, start=1):
    print(f"Époque {epoch} : loss={loss:.4f}")
```

### 2. `zip(*iterables, strict=False)`

Assemble les éléments de même position issus de plusieurs itérables :

```text
y_true : [1, 0, 1]
y_pred : [1, 1, 1]
            │
            ▼  zip(y_true, y_pred, strict=True)
         [(1, 1), (0, 1), (1, 1)]
```

- **Par défaut (`strict=False`)**, `zip` s'arrête silencieusement à la fin de l'itérable le plus court.
- **Depuis Python 3.10**, passer `strict=True` lève une `ValueError` si les longueurs diffèrent. En ML, c'est un garde-fou indispensable pour détecter un désalignement entre `X` et `y` ou entre `y_true` et `y_pred`.
- **Astuce de transposition** : `zip(*matrix)` regroupe les colonnes d'une liste de lignes.

### 3. `sorted(iterable, *, key=None, reverse=False)`

Contrairement à `list.sort()` qui trie **en place** (et retourne `None`), `sorted()` accepte **n'importe quel itérable** et retourne une **nouvelle liste** sans modifier l'original.

- L'algorithme interne de Python est **Timsort** : complexité $O(n \log n)$ dans le pire cas et **tri stable** (deux éléments de même clé conservent leur ordre relatif initial).
- Le paramètre `key` reçoit une fonction appelée une seule fois par élément. Pour trier selon plusieurs critères (ex. F1 décroissant puis latence croissante), on retourne un tuple : `key=lambda exp: (-exp["f1"], exp["latency_ms"])`.

### 4. `any(iterable)` et `all(iterable)`

Ce sont des réductions booléennes à **court-circuit** (*short-circuit*) :
- `any()` s'arrête dès le premier élément évalué comme vrai (`truthy`).
- `all()` s'arrête dès le premier élément évalué comme faux (`falsy`).

Associées à une expression génératrice (ex. `all(x >= 0 for x in values)`), elles évitent de parcourir tout un dataset si le premier élément est déjà invalide.

### 5. `map(func, iterable)` et `filter(func, iterable)`

Héritées de la programmation fonctionnelle, `map` et `filter` retournent des **itérateurs paresseux** (les calculs ne sont effectués qu'au moment de la consommation).

- Quand une fonction existante est déjà nommée (`map(float, raw_scores)` ou `map(str.strip, lines)`), `map` est concis et rapide.
- Dès qu'une `lambda` est nécessaire (`filter(lambda s: s >= 0.5, ...)`), la communauté Python privilégie généralement une **compréhension de liste** ou une **expression génératrice** (voir `3.34` et `3.35`), souvent plus lisible.

---

## 3. Pratique / Code

Le script complet se trouve dans [`exercises/iteration_tools_demo.py`](exercises/iteration_tools_demo.py). Il illustre un mini-flux d'évaluation de prédictions et de classement d'expériences ML.

```python
def evaluate_predictions(y_true: list[int], y_pred: list[int]) -> None:
    """Analyse des prédictions binaires à l'aide des outils d'itération natifs."""
    valid_labels = all(label in (0, 1) for label in y_true)
    has_positive = any(label == 1 for label in y_true)
    print(f"Étiquettes valides (0 ou 1) : {valid_labels}")
    print(f"Au moins un exemple positif : {has_positive}")

    errors: list[tuple[int, int, int]] = []
    for idx, (true_val, pred_val) in enumerate(
        zip(y_true, y_pred, strict=True), start=1
    ):
        if true_val != pred_val:
            errors.append((idx, true_val, pred_val))

    accuracy = (len(y_true) - len(errors)) / len(y_true)
    print(f"Exactitude (accuracy) : {accuracy:.2%}")
    print(f"Erreurs détectées (index 1-based, vrai, prédit) : {errors}")


def rank_models(experiments: list[dict[str, float | str]]) -> list[dict[str, float | str]]:
    """Trie des expériences par score F1 décroissant, puis par latence croissante."""
    return sorted(
        experiments,
        key=lambda exp: (-float(exp["f1"]), float(exp["latency_ms"])),
    )
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/33_iteration_tools/exercises/iteration_tools_demo.py"
```

Sortie vérifiée :

```text
Étiquettes valides (0 ou 1) : True
Au moins un exemple positif : True
Exactitude (accuracy) : 66.67%
Erreurs détectées (index 1-based, vrai, prédit) : [(3, 1, 0), (5, 0, 1)]

Classement des modèles (F1 desc, latence asc) :
  1. gbdt_v1 (F1=0.89, latence=9.1 ms)
  2. rf_v1 (F1=0.89, latence=18.5 ms)
  3. mlp_v1 (F1=0.87, latence=12.0 ms)
  4. logreg_v1 (F1=0.84, latence=4.2 ms)

Scores >= 0.5 (via map + filter) : [0.91, 0.78]
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier `strict=True` dans `zip()`** | Si `y_true` a 1 000 éléments et `y_pred` en a 995, `zip()` tronque sans avertissement et fausse les métriques. | Utiliser systématiquement `zip(a, b, strict=True)` lorsque les séquences doivent avoir la même taille. |
| **Parcourir deux fois un résultat de `zip`, `map` ou `filter`** | Ce sont des itérateurs à usage unique : la deuxième itération est silencieusement vide. | Consommer en une passe ou convertir explicitement en `list`/`tuple` si plusieurs lectures sont nécessaires. |
| **Confondre `all([])` et `any([])`** | En logique mathématique (vérité par vacuité), `all([])` vaut `True` et `any([])` vaut `False`. Un batch vide passerait une validation `all(...)`. | Vérifier d'abord que la collection n'est pas vide (`bool(batch) and all(...)`). |
| **Assigner `res = my_list.sort()`** | `list.sort()` trie en place et retourne `None`, ce qui provoque ensuite des erreurs `NoneType`. | Utiliser `sorted(my_list)` pour obtenir une nouvelle liste triée, ou appeler `my_list.sort()` sans assignation. |
| **Abuser de `map`/`filter` avec des `lambda` complexes** | La syntaxe devient moins lisible que l'équivalent Python idiomatique. | Réserver `map` aux fonctions déjà nommées (`map(float, xs)`) et préférer les compréhensions ou expressions génératrices pour le reste. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle différence y a-t-il entre `zip(a, b)` et `zip(a, b, strict=True)` si `len(a) != len(b)` ? Pourquoi est-ce critique dans un pipeline ML ?
2. Pourquoi `all(x > 0 for x in [])` retourne-t-il `True`, et comment te prémunir contre ce cas limite lors de la validation d'un jeu de données ?
3. Dans quel cas préfères-tu `sorted(items, key=...)` à `items.sort(key=...)` ?

### Mini-exercice pratique

Dans [`exercises/iteration_tools_demo.py`](exercises/iteration_tools_demo.py), ajoute une fonction `has_perfect_model(experiments, min_f1=0.90, max_latency_ms=10.0) -> bool` :
- Utilise `any()` pour vérifier s'il existe au moins un modèle atteignant simultanément `f1 >= min_f1` et `latency_ms <= max_latency_ms`.
- Teste ensuite le cas d'un désalignement en appelant `evaluate_predictions([1, 0, 1], [1, 0])` dans un bloc `try / except ValueError` pour observer l'effet de `strict=True`.

---

## 6. À retenir

- Utilise `enumerate()` au lieu de `range(len(...))` dès que tu as besoin à la fois de l'indice et de la valeur.
- Utilise `zip(..., strict=True)` pour itérer en parallèle tout en garantissant l'alignement des longueurs.
- `sorted()` retourne une nouvelle liste triée (tri stable Timsort) et accepte une fonction `key` pour trier sur un ou plusieurs critères.
- `any()` et `all()` court-circuitent dès que le résultat est connu ; attention au cas d'un itérable vide (`all([]) == True`).
- `map()` et `filter()` produisent des itérateurs paresseux à usage unique ; pour des transformations complexes, préfère les compréhensions ou expressions génératrices.

---

## Références

- Documentation officielle Python 3 — *Built-in Functions* (`enumerate`, `zip`, `sorted`, `any`, `all`, `map`, `filter`) : https://docs.python.org/3/library/functions.html
- Documentation officielle Python 3 — *Sorting Techniques (Sorting HOWTO)* : https://docs.python.org/3/howto/sorting.html
- PEP 618 — *Add Optional Length-Checking To zip* (`strict=True`) : https://peps.python.org/pep-0618/
