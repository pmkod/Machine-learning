# 2.4. Installation et configuration de Python

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 2 — Environnement de développement
- **Point du sommaire** : `2.4. Installation et configuration de Python` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imaginez que vous travailliez sur deux projets Machine Learning en même temps :
- Le **Projet A** (un modèle en production) nécessite `scikit-learn 1.3` et `numpy 1.26`.
- Le **Projet B** (une nouvelle expérience) exige `scikit-learn 1.5` et `numpy 2.0`.

Si vous installez toutes vos bibliothèques au même endroit (dans le Python global de votre ordinateur), installer les dépendances du Projet B va **casser** le Projet A. Et pire encore : vous ne saurez plus expliquer à un collègue ou à un serveur cloud quelles versions exactes installer pour reproduire vos résultats.

La solution en ingénierie Python repose sur deux piliers :
1. **Installer proprement un interpréteur Python moderne** (sans toucher au Python utilisé par le système d'exploitation).
2. **Isoler chaque projet dans son propre environnement virtuel** et **figer ses dépendances** dans un fichier versionné.

---

## 2. Explication structurée

### Comprendre ce qui se passe quand vous tapez `python3`

Lorsque vous lancez `python3` dans un terminal, le shell parcourt les dossiers listés dans la variable d'environnement `PATH` dans l'ordre et exécute le **premier** binaire trouvé. Beaucoup de problèmes de débutants (*« J'ai installé NumPy mais Python dit `ModuleNotFoundError` ! »*) viennent simplement du fait que `pip` a installé le paquet dans un Python **A**, alors que la commande `python3` (ou l'éditeur) exécute un Python **B**.

**Règle d'or** : préférez toujours `python3 -m pip install ...` plutôt que `pip install ...` tout seul, afin de garantir que `pip` installe dans le **même** interpréteur que `python3`.

### Pourquoi un environnement virtuel (`venv`) est obligatoire

Un **environnement virtuel** est un simple dossier (généralement nommé `.venv` à la racine du projet) contenant :
- un lien vers l'interpréteur Python choisi ;
- son propre dossier `site-packages/` pour les bibliothèques tierces ;
- des scripts d'activation qui placent `.venv/bin` (ou `.venv\Scripts` sous Windows) en tête du `PATH`.

```text
Projet_A/
├── .venv/              <-- Isolé (ignoré par Git via .gitignore)
│   └── lib/.../site-packages/  (numpy 1.26, scikit-learn 1.3)
├── requirements.txt    <-- Versionné dans Git
└── src/
```

### Workflow standard avec `venv` et `pip`

```bash
# 1. Créer l'environnement virtuel à la racine du projet
python3 -m venv .venv

# 2. L'activer
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1       # Windows (PowerShell)

# 3. Vérifier quel Python est actif (doit pointer vers .venv)
which python3                      # macOS / Linux

# 4. Mettre à jour pip et installer les paquets
python3 -m pip install --upgrade pip
python3 -m pip install numpy pandas scikit-learn

# 5. Figer les versions exactes pour la reproductibilité
python3 -m pip freeze > requirements.txt

# 6. Quitter l'environnement virtuel
deactivate
```

### Panorama des gestionnaires d'environnements en ML

| Outil | Rôle principal | Forces / Compromis |
| :--- | :--- | :--- |
| **`venv` + `pip`** | Standard intégré à Python (`stdlib`). | Zéro outil externe à installer, léger, universel ; suffisant pour la majorité des projets Python purs. |
| **`uv`** | Gestionnaire ultra-rapide (écrit en Rust) compatible `pip`/`pyproject.toml`. | Très rapide pour résoudre et installer de gros stacks ML, gestion de versions de Python et fichiers lock intégrés. |
| **`conda` / `mamba`** | Gestionnaire d'environnements Python **et** binaires C/C++/CUDA. | Historiquement très utilisé en Data Science pour les dépendances système complexes ; plus lourd que `venv`/`uv`. |
| **`pyenv`** | Gestion de plusieurs versions de Python sur la même machine (3.11, 3.12, 3.13...). | Pratique pour basculer entre versions de Python selon les projets. |

> **Conseil de progression** : maîtrisez d'abord `python3 -m venv` + `python3 -m pip` (le socle standard universel) avant d'adopter un outil plus avancé comme `uv` ou `conda`.

---

## 3. Pratique / Code

Avant d'installer ou d'exécuter un pipeline ML, un bon réflexe d'ingénieur consiste à vérifier **quel interpréteur exact** est actif et s'il est bien isolé dans un environnement virtuel.

Le script [`exercises/check_python_env.py`](exercises/check_python_env.py) réalise ce diagnostic complet avec la bibliothèque standard (`sys`, `os`, `site`).

Extrait clé (détection d'un environnement virtuel) :

```python
def is_in_virtualenv() -> bool:
    """Détecte si l'interpréteur courant s'exécute dans un venv ou virtualenv."""
    return sys.prefix != sys.base_prefix or hasattr(sys, "real_prefix")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/04_python_installation/exercises/check_python_env.py"
```

Exemple de sortie réelle vérifiée (les chemins et la version dépendent de votre installation locale) :

```text
=== Diagnostic de l'environnement Python ===
Version Python       : 3.14.7
Exécutable actif     : /usr/local/opt/python@3.14/bin/python3.14
Dans un venv ?       : NON (Python global/système)
Préfixe actif        : /usr/local/opt/python@3.14/Frameworks/Python.framework/Versions/3.14
Dossier site-packages: site-packages
Entrées dans sys.path: 6

[CONSEIL] Aucun environnement virtuel détecté. Créez-en un avec : python3 -m venv .venv
```

Si vous exécutez ensuite ce même script après avoir activé un `.venv`, `Dans un venv ?` passera à `OUI` et `Exécutable actif` pointera directement dans votre dossier `.venv`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Installer les paquets dans le Python global (`pip install ...`)** | Conflits de versions entre projets et risque de casser des outils système. | Toujours créer et activer un environnement virtuel par projet (`python3 -m venv .venv`). |
| **Commiter le dossier `.venv/` dans Git** | Ajoute des dizaines de milliers de fichiers binaires lourds et non portables entre OS. | Ajouter `.venv/` dans `.gitignore` et ne versionner que `requirements.txt` ou `pyproject.toml`. |
| **Utiliser `pip` sans savoir à quel `python` il est lié** | Provoque des `ModuleNotFoundError` déroutants juste après une installation réussie. | Toujours utiliser `python3 -m pip` et vérifier `sys.executable` en cas de doute. |
| **Ne pas figer les versions des bibliothèques ML** | Une mise à jour majeure (`numpy 1.x` → `2.x`) peut casser un code qui marchait hier. | Enregistrer les versions (`requirements.txt` / lockfile) pour garantir la reproductibilité. |

---

## 5. Vérification

### Questions de compréhension

1. Comment Python sait-il, au niveau de `sys.prefix` et `sys.base_prefix`, qu'il s'exécute dans un environnement virtuel ?
2. Pourquoi recommande-t-on `python3 -m pip install ...` plutôt que `pip install ...` ?
3. Pourquoi ne faut-il jamais versionner le dossier `.venv/` dans Git, et par quoi le remplace-t-on dans le dépôt ?

### Mini-exercice pratique

Modifie [`exercises/check_python_env.py`](exercises/check_python_env.py) pour :
1. Ajouter une vérification qui affiche un avertissement si la version de Python est strictement inférieure à `3.10` (`sys.version_info < (3, 10)`).
2. Afficher également la variable d'environnement `VIRTUAL_ENV` (ou `"<aucune>"` si elle n'est pas définie).
3. Exécuter le script pour vérifier ton affichage.

---

## 6. À retenir

- N'installez **jamais** vos dépendances de projet dans le Python global du système : créez **un environnement virtuel par projet** (`python3 -m venv .venv`).
- Utilisez **`python3 -m pip`** pour garantir la cohérence entre l'interpréteur qui installe et celui qui exécute.
- En cas de `ModuleNotFoundError`, le premier réflexe consiste à vérifier `sys.executable` et l'activation du `venv`.
- Versionnez la **spécification des dépendances** (`requirements.txt` ou `pyproject.toml`), jamais le dossier `.venv/` lui-même.
- La reproductibilité d'un projet ML commence dès la maîtrise exacte de la version de Python et de ses bibliothèques.

---

## Références

- Documentation officielle Python 3 : module [`venv`](https://docs.python.org/3/library/venv.html) (*Creation of virtual environments*) et [`sys`](https://docs.python.org/3/library/sys.html).
- Python Packaging Authority (PyPA), *Python Packaging User Guide* (`packaging.python.org`) — Guides *Installing Packages* et *Virtual Environments*.
- PEP 405 — *Python Virtual Environments*.
