# 3.34. Compréhensions de listes, dictionnaires et ensembles

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3G : Python idiomatique
- **Point du sommaire** : `3.34. Compréhensions de listes, dictionnaires et ensembles` (`sources/table_of_contents.md`)

---

## 1. Intuition

Construire une nouvelle collection en transformant et en filtrant des données est l'une des opérations les plus fréquentes en programmation et en préparation de données (*data preprocessing*). Avec une boucle classique, on répète toujours le même squelette :

```python
valid_ages = []
for age in raw_ages:
    if age is not None and 0 <= age <= 120:
        valid_ages.append(age)
```

Une **compréhension** (*comprehension*) permet d'écrire exactement la même logique en une seule expression déclarative, proche de la notation mathématique d'un ensemble $\{x \in A \mid P(x)\}$ :

```python
valid_ages = [age for age in raw_ages if age is not None and 0 <= age <= 120]
```

Le gain n'est pas seulement esthétique : le code indique immédiatement *quelle structure* on construit (`[]`, `{k: v}`, `{}`) et évite l'état intermédiaire d'une liste vide mutée à la main.

---

## 2. Explication structurée

### Anatomie des 3 types de compréhensions

| Type | Syntaxe générale | Structure produite | Usage typique en ML |
| :--- | :--- | :--- | :--- |
| **Liste** | `[expr for x in it if cond]` | `list` (ordonnée, doublons autorisés) | Nettoyer une colonne, seuiller des probabilités |
| **Dictionnaire** | `{k_expr: v_expr for x in it if cond}` | `dict` (association clé → valeur) | Construire `token_to_id`, inverser un mapping, filtrer des métriques |
| **Ensemble** | `{expr for x in it if cond}` | `set` (unique, recherche en $O(1)$) | Extraire le vocabulaire unique ou les catégories distinctes |

*(Remarque : remplacer les crochets `[...]` par des parenthèses `(...)` ne crée **pas** une compréhension de tuple, mais une **expression génératrice**, étudiée au point `3.35`.)*

### Filtrage (`if` à la fin) vs transformation conditionnelle (`if / else` au début)

C'est une distinction syntaxique essentielle qui piège souvent les débutants :

```text
Filtrer (réduit le nombre d'éléments) :
[x for x in scores if x >= 0.5]
                   ▲── clause de filtre (pas de else)

Transformer (conserve tous les éléments) :
[1 if x >= 0.5 else 0 for x in scores]
 ▲── expression ternaire (toujours avec else)
```

On peut combiner les deux : `[1 if x >= 0.5 else 0 for x in scores if x is not None]`.

### Compréhensions de dictionnaires et d'ensembles

- **Inverser un dictionnaire** (lorsque les valeurs sont uniques et hachables), très courant pour passer de `label_to_id` à `id_to_label` :
  ```python
  id_to_token = {idx: token for token, idx in token_to_id.items()}
  ```
- **Dédoublonner et normaliser** en un passage avec un ensemble :
  ```python
  unique_tags = {tag.strip().lower() for tag in raw_tags if tag.strip()}
  ```

### Compréhensions imbriquées (aplatissement)

Pour aplatir une liste de listes (par exemple des phrases déjà tokenisées en un flux de mots), l'ordre des `for` dans la compréhension est **identique** à celui des boucles `for` imbriquées classiques :

```python
# Équivalent à :
# for doc in documents:
#     for token in doc:
#         if token.isalpha(): ...
tokens = [token.lower() for doc in documents for token in doc if token.isalpha()]
```

**Règle d'ingénierie** : au-delà de **deux niveaux** de boucles ou de conditions complexes, revenez à une boucle `for` classique ou extrayez une fonction auxiliaire. Une compréhension doit rester lisible en un coup d'œil.

### Pourquoi les compréhensions sont souvent plus rapides que `.append()`

Dans CPython, une compréhension de liste utilise une instruction bytecode dédiée (`LIST_APPEND`), évitant de rechercher la méthode `.append` sur la liste à chaque itération. Le gain est modeste mais réel sur des boucles Python pures (pour du calcul numérique massif, on basculera toutefois vers NumPy en Partie 2).

---

## 3. Pratique / Code

Le script complet se trouve dans [`exercises/comprehensions_demo.py`](exercises/comprehensions_demo.py). Il illustre les trois types de compréhensions sur des tâches de prétraitement de données et de NLP.

```python
def build_vocabulary(documents: list[list[str]]) -> tuple[dict[str, int], dict[int, str]]:
    """Construit les tables token -> id et id -> token à partir de documents tokenisés."""
    unique_tokens = {
        token.lower()
        for doc in documents
        for token in doc
        if token.isalpha()
    }
    sorted_tokens = sorted(unique_tokens)

    token_to_id = {token: idx for idx, token in enumerate(sorted_tokens)}
    id_to_token = {idx: token for token, idx in token_to_id.items()}
    return token_to_id, id_to_token
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/34_comprehensions/exercises/comprehensions_demo.py"
```

Sortie vérifiée :

```text
Âges valides : [25, 42, 19, 34]
Prédictions binaires : [0, 1, 0, 1]
Métriques en pourcentage : {'accuracy': 91.0, 'f1': 88.0, 'precision': 90.0}
Vocabulaire (token -> id) : {'est': 0, 'le': 1, 'ml': 2, 'pour': 3, 'python': 4, 'rapide': 5}
Inverse (id -> token) : {0: 'est', 1: 'le', 2: 'ml', 3: 'pour', 4: 'python', 5: 'rapide'}
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Utiliser une compréhension pour des effets de bord** (`[print(x) for x in xs]`) | Construit inutilement une liste de `[None, None, ...]` en mémoire et trompe le lecteur sur l'intention. | Utiliser une simple boucle `for` pour toute action à effet de bord (affichage, écriture fichier, mutation). |
| **Écrire des compréhensions illisibles sur 3+ niveaux** | Difficile à déboguer, à relire en *code review* et à maintenir. | Limiter à 1–2 boucles simples ; sinon écrire une boucle explicite ou une fonction nommée. |
| **Collisions silencieuses de clés en compréhension de `dict`** | Si deux entrées produisent la même clé, la dernière écrase silencieusement la précédente. | Vérifier l'unicité des clés (ou regrouper dans des listes via `collections.defaultdict`). |
| **Construire une liste géante alors qu'une seule passe suffit** | `[f(x) for x in range(10_000_000)]` alloue immédiatement toute la liste en RAM. | Passer à une expression génératrice `(f(x) for x in ...)` lorsque la collection complète n'est pas nécessaire (voir `3.35`). |
| **Confondre `{}` (dict vide) et un ensemble vide** | `{}` crée toujours un dictionnaire vide, jamais un `set`. | Utiliser `set()` pour un ensemble vide et `{x for x in ...}` uniquement pour une compréhension non triviale. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence de comportement (et de syntaxe) entre `[x for x in nums if x > 0]` et `[x if x > 0 else 0 for x in nums]` ?
2. Pourquoi `[print(x) for x in items]` est-il considéré comme un anti-pattern en Python ?
3. Si tu inverses un dictionnaire `d = {"a": 1, "b": 1}` avec `{v: k for k, v in d.items()}`, que se passe-t-il ?

### Mini-exercice pratique

Dans [`exercises/comprehensions_demo.py`](exercises/comprehensions_demo.py) :
1. Écris une compréhension de liste qui normalise `valid_ages` entre `0` et `1` avec la formule min-max : `(x - min_age) / (max_age - min_age)` (en calculant `min_age` et `max_age` avant la compréhension pour éviter de les recalculer à chaque itération).
2. Écris une compréhension de dictionnaire qui compte, pour chaque document du `corpus`, le nombre de tokens alphabétiques valides : `{doc_index: count}`.

---

## 6. À retenir

- Les compréhensions de **listes** (`[...]`), **dictionnaires** (`{k: v ...}`) et **ensembles** (`{x ...}`) expriment de manière concise la construction d'une collection par transformation et filtrage.
- Le `if` en fin de compréhension **filtre** les éléments ; l'expression `a if cond else b` en début de compréhension **transforme** chaque élément.
- Les compréhensions ne doivent jamais servir à exécuter des effets de bord (`print`, mutation externe).
- La lisibilité prime toujours sur la concision : au-delà de deux boucles ou conditions simples, préfère une boucle `for` classique.
- Pour de très gros volumes consommés en une passe, remplace la compréhension de liste par une expression génératrice (point `3.35`).

---

## Références

- Documentation officielle Python 3 — *Data Structures: List Comprehensions* : https://docs.python.org/3/tutorial/datastructures.html#list-comprehensions
- PEP 202 — *List Comprehensions* : https://peps.python.org/pep-0202/
- PEP 274 — *Dict Comprehensions* : https://peps.python.org/pep-0274/
