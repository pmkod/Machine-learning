# 3.23. Modules et packages : organiser son code sur plusieurs fichiers et `if __name__ == "__main__"`

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3D : Fonctions et organisation
- **Point du sommaire** : `3.23. Modules et packages : organiser son code sur plusieurs fichiers et `if __name__ == "__main__`` (`sources/table_of_contents.md`)

---

## 1. Intuition

Tant que ton programme fait 40 lignes, tout mettre dans un seul fichier `script.py` fonctionne très bien. Mais dans un vrai projet de Machine Learning, tu as vite besoin de charger des données, de les nettoyer, d'entraîner un modèle, de calculer des métriques et de sauvegarder des prédictions. Tout entasser dans un seul fichier de 1 500 lignes transforme la moindre modification en parcours du combattant.

Python résout ce problème avec deux concepts très simples :
- Un **module** est tout simplement **un fichier `.py`** qui regroupe des fonctions, constantes ou classes cohérentes (par exemple `ml_utils.py`).
- Un **package** est **un dossier** contenant plusieurs modules (et généralement un fichier `__init__.py`) pour structurer un projet en sous-domaines (`data/`, `models/`, `evaluation/`).

Reste une question pratique immédiate : *comment écrire un module qui puisse à la fois être importé proprement par d'autres fichiers ET exécuté directement pour tester ses fonctions, sans déclencher ses tests à chaque import ?* C'est exactement le rôle de l'idiome **`if __name__ == "__main__":`**.

---

## 2. Explication structurée

### Module vs Package

```text
mon_projet_ml/
├── train.py                  <-- Script point d'entrée
└── ml_pkg/                   <-- Package (dossier)
    ├── __init__.py           <-- Marque le dossier comme package (peut être vide)
    ├── preprocessing.py      <-- Module (fichier .py)
    └── metrics.py            <-- Module (fichier .py)
```

- **Module** : tout fichier `nom.py`. On l'importe avec `import nom` ou `from nom import fonction`.
- **Package** : un répertoire qui organise plusieurs modules en hiérarchie (`from ml_pkg.metrics import compute_mae`). Depuis Python 3.3, les *namespace packages* existent sans `__init__.py`, mais en pratique **conserver un `__init__.py` explicite** reste la convention standard pour la plupart des projets et outils de test (`pytest`).

### Les 4 formes d'import et quand les utiliser

| Syntaxe | Exemple | Recommandation d'ingénieur |
| :--- | :--- | :--- |
| `import module` | `import math` → `math.sqrt(9)` | **Très clair** : on voit toujours d'où vient la fonction, aucun risque de collision de noms. |
| `import module as alias` | `import numpy as np` | Idéal pour les alias standards universels (`np`, `pd`, `plt`) ou pour raccourcir un nom long. |
| `from module import nom` | `from ml_utils import min_max_scale` | Pratique pour importer 2–4 symboles précis dont le nom est explicite. |
| `from module import *` | `from math import *` | **À éviter en production** : pollue l'espace de noms, masque l'origine des fonctions et crée des conflits silencieux. |

### Comment Python trouve un module (`sys.path`)

Lors d'un `import foo`, Python cherche `foo` dans l'ordre suivant :
1. Le cache des modules déjà chargés (`sys.modules`) — un module n'est donc exécuté qu'**une seule fois** par processus.
2. Les modules intégrés (*built-in*).
3. La liste de dossiers `sys.path` : d'abord le dossier du script lancé (ou le répertoire courant en mode interactif), puis la variable d'environnement `PYTHONPATH`, puis la bibliothèque standard et `site-packages` (bibliothèques installées via `pip`).

### Le mécanisme `if __name__ == "__main__":`

Lorsque Python charge un fichier `.py`, il définit automatiquement une variable spéciale `__name__` :
- Si le fichier est **exécuté directement** (`python3 ml_utils.py`), alors `__name__ == "__main__"`.
- Si le fichier est **importé** par un autre fichier (`import ml_utils`), alors `__name__ == "ml_utils"` (le nom du module).

Placer le code d'exécution (tests rapides, lancement du pipeline, appels `print`) sous `if __name__ == "__main__":` garantit que l'importation reste **sans effet de bord**.

---

## 3. Pratique / Code

Nous créons deux fichiers dans le même dossier `exercises/` :
1. Le module réutilisable [`exercises/ml_utils.py`](exercises/ml_utils.py) :

```python
def min_max_scale(values: list[float]) -> list[float]:
    """Normalise une liste de nombres dans l'intervalle [0.0, 1.0]."""
    if not values:
        return []
    low = min(values)
    high = max(values)
    if high == low:
        return [0.0 for _ in values]
    return [(v - low) / (high - low) for v in values]


def mean_absolute_error(y_true: list[float], y_pred: list[float]) -> float:
    """Calcule l'erreur absolue moyenne (MAE)."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Les listes doivent être non vides et de même taille.")
    return sum(abs(t - p) for t, p in zip(y_true, y_pred)) / len(y_true)


if __name__ == "__main__":
    print(f"[ml_utils] Exécution directe (__name__ == {__name__!r})")
    sample = [10.0, 20.0, 30.0]
    print("Normalisation test :", min_max_scale(sample))
```

2. Le script principal [`exercises/run_pipeline.py`](exercises/run_pipeline.py) qui importe `ml_utils` :

```python
import ml_utils
from ml_utils import mean_absolute_error, min_max_scale


def run_demo() -> None:
    """Exécute un mini-pipeline utilisant le module ml_utils."""
    raw_features = [15.0, 25.0, 35.0, 55.0]
    scaled = min_max_scale(raw_features)

    y_true = [100.0, 150.0, 200.0]
    y_pred = [110.0, 140.0, 195.0]
    mae = mean_absolute_error(y_true, y_pred)

    print(f"[run_pipeline] __name__ du script principal : {__name__!r}")
    print(f"[run_pipeline] __name__ du module importé   : {ml_utils.__name__!r}")
    print(f"Features normalisées : {[round(x, 3) for x in scaled]}")
    print(f"MAE calculée         : {mae:.2f}")


if __name__ == "__main__":
    run_demo()
```

Exécution directe du module `ml_utils.py` depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/23_modules_and_packages/exercises/ml_utils.py"
```

Sortie réelle vérifiée :

```text
[ml_utils] Exécution directe (__name__ == '__main__')
Normalisation test : [0.0, 0.5, 1.0]
```

Exécution du script principal `run_pipeline.py` depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/23_modules_and_packages/exercises/run_pipeline.py"
```

Sortie réelle vérifiée :

```text
[run_pipeline] __name__ du script principal : '__main__'
[run_pipeline] __name__ du module importé   : 'ml_utils'
Features normalisées : [0.0, 0.25, 0.5, 1.0]
MAE calculée         : 8.33
```

Remarque clé : lorsque `run_pipeline.py` importe `ml_utils`, le bloc `if __name__ == "__main__":` de `ml_utils.py` **ne s'exécute pas**, car `ml_utils.__name__` vaut `'ml_utils'`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Nommer un fichier comme un module standard (`random.py`, `math.py`, `csv.py`)** | Comme Python cherche d'abord dans le dossier local, ton fichier **masque** la bibliothèque standard et casse les imports (`AttributeError`). | Toujours choisir des noms métier distincts (`sampling_utils.py`, `ml_utils.py`). |
| **Mettre du code exécutable (entraînement, I/O) hors de `if __name__ == "__main__":`** | Le moindre `import` lance involontairement des calculs lourds ou des écritures disque (catastrophique avec `pytest` ou `multiprocessing`). | Ne laisser au niveau racine que les définitions (`def`, `class`, constantes) et protéger tout point d'entrée sous `if __name__ == "__main__":`. |
| **Imports circulaires (`a.py` importe `b.py` qui importe `a.py`)** | Provoque une `ImportError` car le premier module n'est pas encore complètement initialisé. | Extraire les fonctions partagées dans un troisième module commun (ex. `types_utils.py` ou `common.py`). |
| **Utiliser `from module import *`** | Impossible de savoir quel module définit quelle fonction ; risque d'écrasement silencieux de noms. | Importer explicitement le module ou les symboles précis ; regrouper les imports en haut du fichier (standard, tiers, locaux — PEP 8). |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la valeur de `__name__` dans un fichier `preprocessing.py` lorsqu'on exécute `python3 preprocessing.py`, puis lorsqu'on l'importe dans `train.py` ?
2. Pourquoi créer un fichier nommé `random.py` dans ton dossier de travail peut-il casser un script qui fait `import random` ?
3. Quelle différence y a-t-il entre un **module** et un **package** en Python ?

### Mini-exercice pratique

1. Ajoute dans [`exercises/ml_utils.py`](exercises/ml_utils.py) une fonction `root_mean_squared_error(y_true: list[float], y_pred: list[float]) -> float` qui calcule la RMSE ($\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$) en utilisant `math.sqrt` (importé en haut de `ml_utils.py`).
2. Importe cette nouvelle fonction dans [`exercises/run_pipeline.py`](exercises/run_pipeline.py) et affiche la RMSE sur `y_true` et `y_pred`.
3. Vérifie que lancer `run_pipeline.py` n'affiche toujours pas les `print` de test de `ml_utils.py`.

---

## 6. À retenir

- Un **module** est un fichier `.py` ; un **package** est un dossier regroupant des modules (généralement avec `__init__.py`).
- L'importation exécute le module une seule fois et le met en cache dans `sys.modules`.
- `if __name__ == "__main__":` sépare proprement les définitions réutilisables du code exécuté uniquement quand le fichier est lancé en tant que script principal.
- Évite `from module import *`, les imports circulaires et les noms de fichiers identiques à ceux de la bibliothèque standard.
- Selon PEP 8, place tous les imports en haut du fichier en trois groupes séparés : bibliothèque standard, bibliothèques tierces, modules locaux.

---

## Références

- Documentation officielle Python 3 — *Les modules* : https://docs.python.org/fr/3/tutorial/modules.html
- Documentation officielle Python 3 — *`__main__` : environnement de code de plus haut niveau* : https://docs.python.org/fr/3/library/__main__.html
- PEP 8 — *Imports* : https://peps.python.org/pep-0008/#imports
