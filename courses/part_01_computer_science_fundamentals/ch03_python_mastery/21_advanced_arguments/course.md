# 3.21. Arguments avancés : valeurs par défaut, arguments nommés, `*args` et `**kwargs`

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3D : Fonctions et organisation
- **Point du sommaire** : `3.21. Arguments avancés : valeurs par défaut, arguments nommés, `*args` et `**kwargs`` (`sources/table_of_contents.md`)

---

## 1. Intuition

En Machine Learning, presque aucune fonction n'a une signature rigide à deux paramètres fixes. Pense à un modèle scikit-learn comme `RandomForestClassifier` ou à une fonction `train_model(...)` : elle peut accepter une dizaine d'hyperparamètres (taux d'apprentissage, nombre d'époques, profondeur maximale, graine aléatoire…), mais 90 % du temps tu veux garder des **valeurs raisonnables par défaut** et n'en surcharger que deux ou trois de manière lisible.

Parfois aussi, tu ne connais pas à l'avance le **nombre** de valeurs qu'on va te passer (par exemple calculer la moyenne de 3, 5 ou 100 pertes), ou tu écris une fonction « enveloppe » qui doit transmettre des options supplémentaires à une autre fonction sans toutes les lister.

Python offre quatre mécanismes complémentaires pour rendre tes signatures à la fois **concises, lisibles et extensibles** : les **valeurs par défaut**, les **arguments nommés** (*keyword arguments*), **`*args`** et **`**kwargs`**.

---

## 2. Explication structurée

### 1. Arguments positionnels vs arguments nommés

Lors d'un appel, tu peux passer les arguments :
- **Par position** : l'ordre compte (`train("rf", 0.01, 10)`). Rapide mais peu lisible dès qu'il y a plus de 2 ou 3 paramètres.
- **Par nom (*keyword arguments*)** : l'ordre ne compte plus (`train(model_name="rf", epochs=10, learning_rate=0.01)`). Le code devient auto-documenté.

Règle syntaxique : dans un appel, tous les arguments **positionnels** doivent précéder les arguments **nommés**.

### 2. Valeurs par défaut

On définit une valeur par défaut directement dans l'en-tête : `def train(model_name, learning_rate=0.01, epochs=10):`.
- Les paramètres **sans** valeur par défaut doivent toujours être placés **avant** ceux qui en ont une.
- Si l'appelant omet le paramètre, Python utilise la valeur par défaut.

> **Attention critique (piège classique de Python)** : les valeurs par défaut sont évaluées **une seule fois, au moment où `def` est exécuté**, et non à chaque appel de la fonction. Il ne faut donc **jamais** utiliser un objet mutable (`[]`, `{}`) comme valeur par défaut. On utilise toujours `None` puis on crée un nouvel objet dans le corps de la fonction.

### 3. Nombre variable d'arguments : `*args` et `**kwargs`

| Syntaxe | Ce qu'elle capture | Type reçu dans la fonction | Usage typique |
| :--- | :--- | :--- | :--- |
| `*args` | Tous les arguments **positionnels** supplémentaires | `tuple` | Fonctions d'agrégation (`mean_loss(0.8, 0.6, 0.5)`), wrappers génériques. |
| `**kwargs` | Tous les arguments **nommés** supplémentaires non déclarés | `dict` | Hyperparamètres dynamiques (`n_estimators=200, max_depth=12`), transfert d'options. |

Les noms `args` et `kwargs` sont des conventions fortes (PEP 8 / communauté Python) ; ce sont en réalité les étoiles `*` et `**` qui réalisent l'opération. On peut écrire `*losses` ou `**hyperparams` quand un nom métier est plus clair.

### 4. Ordre complet d'une signature Python

Python impose un ordre strict dans la définition d'une fonction :

```text
def f(pos_only, /, standard, *, kw_only, **kwargs)
# ou plus couramment :
def f(obligatoires, defauts=..., *args, kw_only=..., **kwargs):
```

- Tout paramètre placé **après `*` ou `*args`** devient **uniquement nommé** (*keyword-only*) : l'appelant est obligé d'écrire son nom, ce qui évite les erreurs d'ordre sur des booléens ou des seuils.
- Le séparateur `/` (introduit en Python 3.8) rend les paramètres qui le précèdent **uniquement positionnels** (*positional-only*), utile dans les API de bibliothèques.

### 5. L'opération symétrique : le déballage (*unpacking*) à l'appel

À l'appel d'une fonction, `*` et `**` jouent le rôle inverse :
- `mean_loss(*[0.4, 0.35, 0.3])` déballe la liste en 3 arguments positionnels `mean_loss(0.4, 0.35, 0.3)`.
- `build_config("mlp", **{"dropout": 0.2, "batch_size": 64})` déballe le dictionnaire en arguments nommés `dropout=0.2, batch_size=64`.

---

## 3. Pratique / Code

Le script [`exercises/training_config.py`](exercises/training_config.py) illustre une fabrique de configuration d'expérience ML combinant valeurs par défaut sûres (`tags=None`), `**hyperparams`, `*losses` et déballage `*` / `**`.

```python
def build_experiment_config(
    model_name: str,
    learning_rate: float = 0.01,
    epochs: int = 10,
    tags: list[str] | None = None,
    **hyperparams: float | int | str | bool,
) -> dict[str, object]:
    """Construit un dictionnaire de configuration reproductible pour un entraînement."""
    # Bon réflexe : créer une nouvelle liste si tags vaut None (jamais tags=[])
    safe_tags = list(tags) if tags is not None else []

    config: dict[str, object] = {
        "model": model_name,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "tags": safe_tags,
    }
    config.update(hyperparams)
    return config


def mean_loss(*losses: float) -> float:
    """Calcule la moyenne d'un nombre variable de valeurs de perte."""
    if not losses:
        raise ValueError("Au moins une valeur de perte est requise.")
    return sum(losses) / len(losses)
```

Pour exécuter le script depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/21_advanced_arguments/exercises/training_config.py"
```

Sortie réelle vérifiée :

```text
Baseline : {'model': 'logistic_regression', 'learning_rate': 0.01, 'epochs': 10, 'tags': []}
Random Forest : {'model': 'random_forest', 'learning_rate': 0.01, 'epochs': 1, 'tags': ['tabular', 'v1'], 'n_estimators': 200, 'max_depth': 12}
Perte moyenne (4 époques) : 0.6050
Perte moyenne (liste déballée) : 0.3500
MLP : {'model': 'mlp', 'learning_rate': 0.001, 'epochs': 10, 'tags': [], 'dropout': 0.2, 'batch_size': 64}
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Valeur par défaut mutable (`def f(tags=[]):`)** | La même liste en mémoire est partagée entre tous les appels qui omettent `tags`, créant des fuites d'état invisibles. | Toujours utiliser `tags: list[str] \| None = None` et initialiser `[]` dans le corps de la fonction. |
| **Abuser de `**kwargs` partout** | Masque les paramètres réellement attendus, casse l'autocomplétion de l'IDE et retarde la détection des fautes de frappe jusqu'à l'exécution. | Déclarer explicitement les paramètres connus ; réserver `**kwargs` aux wrappers, décorateurs et configurations réellement extensibles. |
| **Passer 5+ arguments positionnels (dont des booléens)** | Un appel comme `train(data, 0.01, True, False, 32)` est illisible et facile à inverser. | Utiliser des arguments nommés à l'appel, voire imposer le passage par nom avec `*` dans la signature. |
| **Modifier directement la liste passée en argument `tags`** | Si la fonction fait `tags.append(...)`, elle modifie la liste de l'appelant. | Copier défensivement (`list(tags)`) quand on construit une nouvelle configuration. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi `def add_metric(name, history=[]):` est-il un bug célèbre en Python ? Que se passe-t-il au deuxième appel sans passer `history` ?
2. Quelle est la différence entre `*` dans la **définition** d'une fonction (`def f(*args):`) et `*` dans l'**appel** d'une fonction (`f(*values)`) ?
3. Quel est l'intérêt de placer un `*` seul dans une signature comme `def evaluate(y_true, y_pred, *, threshold=0.5):` ?

### Mini-exercice pratique

Modifie [`exercises/training_config.py`](exercises/training_config.py) pour :
1. Imposer que `learning_rate`, `epochs` et `tags` soient des arguments **uniquement nommés** (à l'aide de `*` après `model_name`).
2. Écrire une fonction `describe_run(name: str, *scores: float, **meta: object) -> str` qui retourne une chaîne résumant le nom du run, la moyenne des scores (via `mean_loss(*scores)`) et les métadonnées sous forme `clé=valeur`.
3. Tester `describe_run` avec un appel direct puis avec une liste de scores et un dictionnaire de métadonnées déballés via `*` et `**`.

---

## 6. À retenir

- Les **valeurs par défaut** rendent les paramètres optionnels, mais ne doivent **jamais** être des objets mutables (`[]`, `{}`).
- Les **arguments nommés** améliorent fortement la lisibilité et évitent les inversions d'ordre.
- `*args` collecte un nombre variable d'arguments positionnels dans un `tuple` ; `**kwargs` collecte les arguments nommés supplémentaires dans un `dict`.
- Symétriquement, `*sequence` et `**mapping` permettent de **déballer** des structures existantes lors d'un appel.
- Le compromis d'ingénierie : privilégier des signatures explicites et utiliser `*args` / `**kwargs` uniquement lorsque la flexibilité est réellement nécessaire.

---

## Références

- Documentation officielle Python 3 — *En savoir plus sur la définition de fonctions* : https://docs.python.org/fr/3/tutorial/controlflow.html#more-on-defining-functions
- Documentation officielle Python 3 — *FAQ : Pourquoi les valeurs par défaut partagées entre objets posent problème* : https://docs.python.org/fr/3/faq/programming.html#why-are-default-values-shared-between-objects
- PEP 3102 — *Keyword-Only Arguments* : https://peps.python.org/pep-3102/
