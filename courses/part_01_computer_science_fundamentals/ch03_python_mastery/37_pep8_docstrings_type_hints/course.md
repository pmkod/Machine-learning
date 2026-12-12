# 3.37. Bonnes pratiques, style PEP 8, docstrings et annotations de types (*type hints*)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3G/3H : Qualité et Projets
- **Point du sommaire** : `3.37. Bonnes pratiques, style PEP 8, docstrings et annotations de types (*type hints*)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Un code qui « fonctionne » aujourd'hui dans un notebook ou un script personnel peut devenir incompréhensible six mois plus tard — y compris pour son propre auteur. En ingénierie logicielle et en Machine Learning, **le code est lu beaucoup plus souvent qu'il n'est écrit** : par vos collègues, par vos relecteurs, et par vous-même lors du débogage d'un pipeline en production.

Trois piliers complémentaires rendent un code Python lisible, maintenable et fiable :
- **PEP 8** : des conventions de mise en forme et de nommage partagées par toute la communauté Python.
- **Les *docstrings*** : une documentation intégrée directement dans les modules, classes et fonctions, expliquant *pourquoi* et *comment* les utiliser.
- **Les annotations de types (*type hints*)** : des indications explicites sur les types attendus en entrée et en sortie, qui clarifient le contrat d'une fonction et permettent à des outils d'analyse statique de détecter des bugs avant même l'exécution.

---

## 2. Explication structurée

### Le guide de style PEP 8

**PEP** signifie *Python Enhancement Proposal*. La **PEP 8** (*Style Guide for Python Code*) définit les conventions standard de présentation du code Python :

| Élément | Convention PEP 8 | Exemple correct | À éviter |
| :--- | :--- | :--- | :--- |
| **Indentation** | 4 espaces par niveau (jamais de tabulations mélangées) | `    return x` | `\treturn x` |
| **Longueur de ligne** | 79 caractères recommandés (88 ou 100 tolérés en équipe avec formateur) | Découper les appels longs | Lignes de 150 caractères |
| **Variables et fonctions** | `snake_case` (minuscules + underscores) | `compute_binary_metrics` | `computeBinaryMetrics` |
| **Classes** | `PascalCase` (*CapWords*) | `BinaryMetrics` | `binary_metrics` |
| **Constantes** | `UPPER_SNAKE_CASE` | `DEFAULT_THRESHOLD = 0.5` | `defaultThreshold = 0.5` |
| **Imports** | En haut du fichier, groupés : stdlib, bibliothèques tierces, modules locaux | `import os` puis `import numpy` | Imports éparpillés |
| **Comparaison à `None`** | Utiliser `is` / `is not` | `if x is None:` | `if x == None:` |

En pratique, un ingénieur ne vérifie pas PEP 8 à la main : il automatise le formatage et le contrôle statique (*linting*) avec des outils comme **Ruff**, **Black** ou **Flake8** dans son éditeur et sa CI.

### Les *docstrings* (PEP 257)

Une **docstring** est une chaîne de caractères placée immédiatement en première instruction d'un module, d'une classe ou d'une fonction, entre triples guillemets `"""..."""`. Contrairement aux commentaires `#` (qui expliquent un détail interne ponctuel), la docstring est rattachée à l'objet Python dans son attribut `__doc__` et exploitée par `help()`, les IDE et les générateurs de documentation.

En data science et ML, deux styles sont très répandus :
- **Style Google** : sections `Args:`, `Returns:`, `Raises:` (compact et très lisible).
- **Style NumPy** : sections soulignées (`Parameters`, `Returns`, `Raises`), standard dans NumPy, SciPy et scikit-learn.

### Les annotations de types (*type hints*, PEP 484)

Python reste un langage à **typage dynamique** : les annotations de types ne bloquent pas l'exécution si un mauvais type est passé. En revanche, elles apportent trois bénéfices majeurs :
1. **Documentation exécutable et précise** : savoir immédiatement si `probabilities` attend une séquence de flottants ou un tableau d'entiers.
2. **Meilleure autocomplétion dans l'IDE** (VS Code / PyCharm).
3. **Vérification statique avant exécution** avec des outils comme **mypy** ou **pyright** pour repérer un `None` non géré ou une inversion d'arguments.

Depuis Python 3.9–3.10, on utilise directement les types natifs (`list[int]`, `dict[str, float]`, `float | None`) et les types abstraits de `collections.abc` ou `typing` (comme `Sequence[float]` quand une fonction accepte indifféremment une `list` ou un `tuple`). L'import `from __future__ import annotations` garantit une évaluation différée des annotations, utile pour la compatibilité et les références anticipées.

---

## 3. Pratique / Code

L'exemple suivant applique PEP 8, docstrings (style Google) et annotations de types au calcul de métriques de classification binaire (accuracy, précision, rappel).

Le script complet se trouve dans [`exercises/clean_metrics.py`](exercises/clean_metrics.py).

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

DEFAULT_THRESHOLD: float = 0.5


@dataclass(frozen=True)
class BinaryMetrics:
    """Regroupe les métriques principales d'un classifieur binaire."""

    accuracy: float
    precision: float
    recall: float


def binarize_probabilities(
    probabilities: Sequence[float],
    threshold: float = DEFAULT_THRESHOLD,
) -> list[int]:
    """Convertit des probabilités en prédictions binaires (0 ou 1).

    Args:
        probabilities: Probabilités prédites comprises dans [0.0, 1.0].
        threshold: Seuil de décision au-delà duquel la classe 1 est prédite.

    Returns:
        Liste d'entiers binaires (0 ou 1) de même longueur que l'entrée.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Seuil invalide : {threshold} (attendu dans [0.0, 1.0]).")
    return [1 if prob >= threshold else 0 for prob in probabilities]
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/37_pep8_docstrings_type_hints/exercises/clean_metrics.py"
```

Sortie observée :

```text
Prédictions binaires : [1, 0, 1, 0, 1, 1, 0, 0]
Accuracy  : 75.00%
Précision : 75.00%
Rappel    : 75.00%
Annotations de compute_binary_metrics : {'y_true': 'Sequence[int]', 'y_pred': 'Sequence[int]', 'return': 'BinaryMetrics'}
```

**Ce que cet exemple montre :**
- La signature `compute_binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> BinaryMetrics` indique immédiatement les entrées acceptées et la structure retournée.
- L'utilisation d'une `dataclass(frozen=True)` rend le résultat immuable et plus clair qu'un tuple anonyme `(0.75, 0.75, 0.75)` dont on oublie l'ordre des éléments.
- Les annotations restent inspectables à l'exécution via `__annotations__`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Croire que les *type hints* valident les données à l'exécution** | Python n'empêche pas d'appeler `binarize_probabilities(["abc"])` au runtime : l'erreur survient plus tard. | Utiliser un vérificateur statique (`mypy` / `pyright`) **et** valider explicitement les entrées critiques (`ValueError`). |
| **Sur-commenter l'évident** | Écrire `# incrémente i de 1` alourdit le code et finit par devenir obsolète lors des refactorisations. | Nommer clairement les variables/fonctions, documenter le contrat dans la docstring, et réserver `#` au *pourquoi*. |
| **Annotations trop restrictives (`list[float]` au lieu de `Sequence[float]`)** | Empêche un appelant de passer un `tuple` (en lecture seule) alors que la fonction ne modifie pas la collection. | Accepter des types abstraits en entrée (`Sequence`, `Mapping`, `Iterable`) et renvoyer des types concrets (`list`, `dict`). |
| **Vérifier PEP 8 manuellement** | Perte de temps et débats stériles en revue de code sur les espaces ou les guillemets. | Configurer un formateur/linter automatique (Ruff ou Black) et se concentrer sur la logique et l'architecture. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre un commentaire `#` et une *docstring* `"""..."""` en Python ?
2. Si une fonction est annotée `def scale(x: float) -> float:`, que se passe-t-il à l'exécution si on l'appelle avec une chaîne de caractères `"10"` ?
3. Pourquoi préfère-t-on souvent retourner une `dataclass` typée plutôt qu'un `dict` ou un `tuple` non typé pour les métriques d'un modèle ML ?

### Mini-exercice pratique

Modifie [`exercises/clean_metrics.py`](exercises/clean_metrics.py) pour :
1. Ajouter un champ `f1_score: float` à `BinaryMetrics`.
2. Calculer le score F1 (`2 * precision * recall / (precision + recall)`, ou `0.0` si le dénominateur est nul) dans `compute_binary_metrics`.
3. Mettre à jour la docstring de `BinaryMetrics` et vérifier que le script s'exécute sans erreur.

---

## 6. À retenir

- **PEP 8** standardise le style du code Python (`snake_case`, `PascalCase`, `UPPER_SNAKE_CASE`, indentation de 4 espaces, imports ordonnés).
- Les **docstrings** (PEP 257) documentent le rôle, les paramètres, les valeurs de retour et les exceptions d'une fonction ou d'une classe, et sont accessibles via `__doc__` et `help()`.
- Les **annotations de types** (PEP 484) clarifient les contrats d'interface et permettent la détection précoce de bugs via `mypy` ou `pyright`.
- Les *type hints* ne remplacent pas la validation des données à l'exécution pour les cas invalides.
- L'outillage automatisé (formateurs, linters, type checkers) garantit une qualité homogène sur tout un projet ML.

---

## Références

- Guido van Rossum, Barry Warsaw, Alyssa Coghlan — *PEP 8 – Style Guide for Python Code* (peps.python.org).
- David Goodger, Guido van Rossum — *PEP 257 – Docstring Conventions* (peps.python.org).
- Guido van Rossum, Jukka Lehtosalo, Łukasz Langa — *PEP 484 – Type Hints* (peps.python.org).
- Documentation officielle Python — Module `typing` (*Support for type hints*).
