# 1.7. Les outils et technologies d'un ingénieur ML

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 1 — Introduction à l'intelligence artificielle
- **Point du sommaire** : `1.7. Les outils et technologies d'un ingénieur ML` (`sources/table_of_contents.md`)

---

## 1. Intuition

Quand on découvre l'écosystème Machine Learning, la quantité d'outils peut sembler écrasante : Python, NumPy, pandas, scikit-learn, PyTorch, Docker, MLflow, FastAPI, Kubernetes, cloud…

La clé pour ne pas se perdre est de comprendre que **chaque outil répond à une couche précise du cycle de vie ML**. On n'apprend pas tous les outils d'un coup : on maîtrise d'abord le socle fondamental (Python, Git, manipulation de données, ML classique), puis on ajoute les outils de Deep Learning et de mise en production au moment où le projet en a réellement besoin.

---

## 2. Explication structurée

### Cartographie de la stack ML par couches

```text
[ Couche 5 : Déploiement & Ops ]   FastAPI, Docker, CI/CD (GitHub Actions), Airflow, Cloud
[ Couche 4 : Expérimentation   ]   Jupyter, MLflow / Weights & Biases, DVC, pytest
[ Couche 3 : Modélisation      ]   scikit-learn, XGBoost / LightGBM, PyTorch, TensorFlow/Keras
[ Couche 2 : Données & Calcul  ]   NumPy, pandas / Polars, SQL, Matplotlib / Seaborn
[ Couche 1 : Socle logiciel    ]   Python 3, venv / uv / Conda, Git, Shell Linux/macOS
```

### Rôle des principaux outils

| Couche | Outils de référence | Rôle concret |
| :--- | :--- | :--- |
| **Socle logiciel** | **Python 3**, **Git**, **Shell (bash/zsh)**, `venv` / `uv` / Conda | Écrire du code propre, isoler les dépendances par projet, versionner le code et collaborer |
| **Données & calcul** | **SQL**, **NumPy**, **pandas** (ou Polars), **Matplotlib** | Extraire des données, manipuler des tableaux numériques et tabulaires, explorer et visualiser |
| **ML classique** | **scikit-learn**, **XGBoost**, **LightGBM** | Prétraitement, validation croisée, baselines et modèles tabulaires performants |
| **Deep Learning & NLP** | **PyTorch**, **TensorFlow / Keras**, **Hugging Face Transformers** | Construire, entraîner et réutiliser des réseaux de neurones profonds et modèles pré-entraînés |
| **Expérimentation & qualité** | **Jupyter Notebooks**, **pytest**, **MLflow**, **DVC** | Explorer interactivement, tester le code automatiquement, tracer expériences, métriques et jeux de données |
| **Mise en production** | **FastAPI**, **Docker**, **GitHub Actions**, **Airflow / Prefect** | Exposer un modèle via API, garantir un environnement identique partout, automatiser tests et pipelines |

### Notebooks Jupyter vs scripts/modules Python (`.py`)

Les deux outils sont complémentaires et non concurrents :
- **Jupyter Notebook (`.ipynb`)** : idéal pour l'exploration de données (EDA), la visualisation et le prototypage rapide.
- **Modules Python (`.py`)** : indispensables pour le code réutilisable, les tests automatisés (`pytest`), la revue de code sur Git et la mise en production.

### Ordre d'apprentissage recommandé (aligné avec notre parcours)

1. **Phase 1 (Fondamentaux)** : Python 3, environnements virtuels, Git, ligne de commande.
2. **Phase 2 (Data & ML classique)** : NumPy, pandas, Matplotlib, SQL, scikit-learn.
3. **Phase 3 (Deep Learning)** : PyTorch (et/ou Keras), GPU, écosystème Hugging Face.
4. **Phase 4 (MLOps & Production)** : tests (`pytest`), FastAPI, Docker, suivi d'expériences (MLflow), CI/CD.

---

## 3. Pratique / Code

Avant même d'installer des bibliothèques externes, un ingénieur ML sait **diagnostiquer son environnement Python** et **garantir la reproductibilité** d'une expérience grâce aux graines aléatoires (*seeds*).

Le script [`exercises/env_diagnostics.py`](exercises/env_diagnostics.py) utilise uniquement la bibliothèque standard Python pour inspecter la version de Python, le système d'exploitation, la présence éventuelle des bibliothèques ML courantes et vérifier qu'un tirage aléatoire avec une graine fixée (`seed=42`) est strictement reproductible.

```python
import importlib.util
import json
import platform
import random
import sys

ML_PACKAGES = ("numpy", "pandas", "sklearn", "torch")


def check_installed_packages(packages: tuple[str, ...]) -> dict[str, bool]:
    """Vérifie si les bibliothèques ML courantes sont disponibles dans l'environnement actif."""
    return {pkg: importlib.util.find_spec(pkg) is not None for pkg in packages}


def reproducible_sample(seed: int = 42, size: int = 5) -> list[int]:
    """Génère un tirage reproductible grâce à une graine aléatoire locale."""
    rng = random.Random(seed)
    return [rng.randint(1, 100) for _ in range(size)]
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch01_intro_to_ai/07_ml_engineer_tools/exercises/env_diagnostics.py"
```

Sortie vérifiée (sur l'environnement Python standard utilisé ici, sans bibliothèques ML installées dans l'interpréteur système) :

```json
{
  "python_version": "3.14.7",
  "platform": "Darwin",
  "packages_detected": {
    "numpy": false,
    "pandas": false,
    "sklearn": false,
    "torch": false
  },
  "run_1_seed_42": [
    82,
    15,
    4,
    95,
    36
  ],
  "run_2_seed_42": [
    82,
    15,
    4,
    95,
    36
  ],
  "reproducible": true
}
```

Note : les champs `python_version`, `platform` et `packages_detected` reflètent l'environnement local où le script est lancé ; en revanche, `run_1_seed_42` et `run_2_seed_42` restent identiques d'une exécution à l'autre.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Installer tous les paquets dans le Python global** | Conflits de versions entre projets (« ça marche sur ma machine ») et environnement impossible à reproduire. | Créer un environnement virtuel isolé par projet (`venv`, `uv` ou Conda) et figer les versions (`requirements.txt` / `pyproject.toml`). |
| **Courir après chaque nouvel outil à la mode** | Dispersion, perte de temps et manque de profondeur sur les bases qui restent stables sur 10 ans. | Maîtriser solidement les fondamentaux (Python, Git, SQL, NumPy, scikit-learn) avant d'empiler des frameworks. |
| **Oublier la reproductibilité (graines, versions)** | Deux lancements donnent des résultats différents sans qu'on puisse diagnostiquer pourquoi. | Fixer les graines aléatoires et journaliser versions de Python, bibliothèques et données. |
| **Tout déployer depuis un notebook** | Difficile à tester, versionner proprement et automatiser dans un pipeline CI/CD. | Réserver les notebooks à l'exploration et migrer la logique métier dans des modules `.py` testés. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi utilise-t-on un environnement virtuel isolé par projet plutôt que d'installer toutes les bibliothèques ML globalement ?
2. Quelle est la différence d'usage entre **scikit-learn** et **PyTorch** ?
3. Quel problème concret résolvent des outils comme **Docker** et **MLflow** dans le quotidien d'un ingénieur ML ?

### Mini-exercice pratique

Modifie [`exercises/env_diagnostics.py`](exercises/env_diagnostics.py) pour :
- ajouter `"matplotlib"` et `"fastapi"` à `ML_PACKAGES` ;
- ajouter une vérification qui compare `reproducible_sample(seed=42)` avec `reproducible_sample(seed=7)` et affiche `"different_seeds_differ": True/False` dans le rapport JSON.

---

## 6. À retenir

- L'ensemble des outils d'un ingénieur ML s'organise en **couches** : socle logiciel, données/calcul, modélisation, expérimentation et production/MLOps.
- **Python, Git, SQL, NumPy, pandas et scikit-learn** constituent le socle indispensable avant d'aborder le Deep Learning et le MLOps avancé.
- L'**isolation des environnements** et la **reproductibilité** (graines aléatoires, versions figées) sont des réflexes non négociables dès le premier projet.
- Les notebooks servent à **explorer** ; les modules `.py` testés et versionnés servent à **industrialiser**.
- On choisit un outil pour le problème qu'il résout, jamais par simple effet de mode.

---

## Références

- Documentation officielle Python 3 : *The Python Standard Library* (`venv`, `importlib`, `random`, `json`) — https://docs.python.org/3/
- Documentation officielle scikit-learn — https://scikit-learn.org/stable/
- Documentation officielle PyTorch — https://pytorch.org/docs/stable/
- Scott Chacon & Ben Straub, *Pro Git* (2e éd.) — https://git-scm.com/book/en/v2
- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3e éd., O'Reilly) — Chapitre 2 (environnement de travail et outils).
