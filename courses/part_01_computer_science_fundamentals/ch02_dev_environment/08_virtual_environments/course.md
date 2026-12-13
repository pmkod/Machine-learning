# 2.8. Environnements virtuels et gestion des dépendances

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 2 — Environnement de développement
- **Point du sommaire** : `2.8. Environnements virtuels et gestion des dépendances` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imaginez que vous travailliez sur deux projets Python sur la même machine :
- le **Projet A** (un modèle en production depuis l'an dernier) dépend de `numpy 1.26` et `scikit-learn 1.3` ;
- le **Projet B** (un nouveau prototype) nécessite `numpy 2.0` et `scikit-learn 1.5`.

Si vous installez toutes vos bibliothèques globalement dans le Python du système, installer celles du Projet B va **écraser** celles du Projet A et casser son fonctionnement. Pire encore : certaines mises à jour peuvent casser des outils internes de votre système d'exploitation.

Un **environnement virtuel** crée un espace d'exécution isolé pour chaque projet, avec son propre répertoire de bibliothèques installées. Couplé à un fichier qui liste précisément les dépendances et leurs versions, il élimine le célèbre problème du *« ça marche sur ma machine »* et garantit la **reproductibilité** de vos expériences ML.

---

## 2. Explication structurée

### Comment fonctionne un environnement virtuel (`venv`) ?

Un environnement virtuel Python (créé avec le module standard `venv`) n'est pas une machine virtuelle lourde : c'est un simple dossier (souvent nommé `.venv/` à la racine du projet) contenant :
- un lien vers l'interpréteur Python de base (`bin/python` sur macOS/Linux ou `Scripts\python.exe` sur Windows),
- un répertoire `site-packages/` **privé** où `pip` installe uniquement les bibliothèques de ce projet,
- des scripts d'activation qui modifient temporairement la variable `PATH` de votre terminal.

```text
Python Système (/usr/bin/python3)
   ├── Projet A/.venv/  --> site-packages/ { numpy==1.26.4, scikit-learn==1.3.2 }
   └── Projet B/.venv/  --> site-packages/ { numpy==2.0.2,  scikit-learn==1.5.2 }
```

### Workflow de base avec `venv` et `pip`

```bash
# 1. Créer l'environnement virtuel dans le dossier du projet
python3 -m venv .venv

# 2. L'activer
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\Activate.ps1       # Windows (PowerShell)

# 3. Installer des paquets dans cet environnement isolé
python -m pip install scikit-learn pandas

# 4. Exporter les versions exactes installées
python -m pip freeze > requirements.txt

# 5. Quitter l'environnement
deactivate
```

> **Bon réflexe** : préférer `python -m pip install ...` à `pip install ...` garantit que vous installez bien dans l'interpréteur `python` actif.

### Panorama des outils modernes en Python et ML

| Outil | Rôle principal | Forces | Limites / Cas d'usage |
| :--- | :--- | :--- | :--- |
| **`venv` + `pip`** | Standard intégré à Python | Zéro installation externe, universel, simple | Ne gère pas la version de Python elle-même ni les dépendances système non-Python ; pas de *lockfile* natif complet |
| **`uv`** | Gestionnaire tout-en-un rapide (Astral) | Très rapide (écrit en Rust), gère Python, `venv`, `pyproject.toml` et `uv.lock` | Outil récent, mais déjà très adopté dans l'écosystème Python moderne |
| **`conda` / `mamba`** | Gestionnaire d'environnements multi-langages | Gère les binaires C/C++, CUDA, R et la version de Python | Plus lourd ; attention aux licences des canaux commerciaux Anaconda (privilégier `conda-forge`) |
| **`Poetry`** | Gestion de paquets et projets Python | Standard `pyproject.toml`, résolution propre et `poetry.lock` | Un peu plus verbeux pour de simples scripts d'exploration |

### Versionnage sémantique et reproductibilité

La plupart des bibliothèques Python suivent (ou s'inspirent du) **versionnage sémantique (*SemVer*)** : `MAJEURE.MINEURE.CORRECTIF` (ex. `2.1.4`) :
- **MAJEURE** (`2`) : changements pouvant casser la compatibilité descendante (*breaking changes*).
- **MINEURE** (`1`) : nouvelles fonctionnalités rétrocompatibles.
- **CORRECTIF / PATCH** (`4`) : corrections de bugs rétrocompatibles.

Dans un fichier de dépendances, on distingue deux niveaux :
1. **Les dépendances directes** (ex. dans `pyproject.toml`) : ce dont votre code a directement besoin, avec des bornes souples (`scikit-learn>=1.5,<2.0` ou `~=1.5.0`).
2. **Le fichier de verrouillage (*lockfile*)** (ex. `requirements.txt` figé avec `==`, `uv.lock`, `poetry.lock`) : la liste exhaustive de **toutes** les dépendances (directes et transitives) figées à la version exacte pour reproduire un entraînement à l'identique des mois plus tard.

---

## 3. Pratique / Code

Comment vérifier par programme si votre script tourne bien dans un environnement virtuel, et comment contrôler automatiquement la qualité d'un fichier `requirements.txt` ?

En Python, le critère officiel pour détecter un `venv` est `sys.prefix != sys.base_prefix`. Le script [`exercises/dependency_audit.py`](exercises/dependency_audit.py) combine cette vérification avec un auditeur de dépendances qui repère les versions non figées et les doublons.

```python
import re
import sys

REQUIREMENT_PATTERN = re.compile(
    r"^(?P<name>[A-Za-z0-9_.-]+)(?P<spec>(==|>=|<=|~=|!=|>|<)[^\s]+)?$"
)


def is_in_virtualenv() -> bool:
    """Retourne True si Python s'exécute dans un environnement virtuel."""
    return sys.prefix != sys.base_prefix
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/08_virtual_environments/exercises/dependency_audit.py"
```

Sortie réelle vérifiée (selon votre version de Python et si un `venv` est actif) :

```text
=== Environnement Python actif ===
Version Python : 3.14.7
Dans un venv ? : False

=== Audit de requirements.txt ===
Figées (==)   : ['numpy==1.26.4', 'scikit-learn==1.5.2', 'numpy==2.0.0']
Non figées    : ['pandas>=2.0.0', 'matplotlib']
Doublons      : ['numpy==2.0.0']
Invalides     : []
```

**Ce que cet exemple montre :**
- La détection `sys.prefix != sys.base_prefix` indique immédiatement si le script s'exécute dans le Python global (`False`) ou dans un environnement isolé (`True`).
- L'auditeur repère trois problèmes fréquents en ML : des paquets sans version exacte (`pandas>=2.0.0`, `matplotlib`) qui risquent de changer silencieusement, et un doublon conflictuel (`numpy==1.26.4` et `numpy==2.0.0`).

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Installer des paquets dans le Python global** | Conflits entre projets et risque de casser des outils système. | Créer et activer un `.venv` dédié dès le premier jour de chaque projet. |
| **Commiter `.venv/` dans Git** | Ajoute des milliers de fichiers binaires lourds, spécifiques à votre OS et votre architecture CPU. | Ajouter `.venv/` dans `.gitignore` et ne versionner que les fichiers déclaratifs (`pyproject.toml`, `requirements.txt`, lockfile). |
| **Ne pas figer les versions en ML** | Une mise à jour mineure de `numpy` ou `scikit-learn` peut changer des résultats numériques ou casser la sérialisation d'un modèle. | Maintenir un fichier de verrouillage (*lockfile* ou `requirements.txt` avec `==`) pour tout pipeline reproductible. |
| **Mélanger `conda` et `pip` sans ordre** | Les deux résolveurs ne partagent pas toujours leurs métadonnées, ce qui peut créer des incompatibilités binaires. | Installer un maximum de paquets via un seul gestionnaire principal (et n'utiliser `pip` dans `conda` qu'en dernier recours). |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi ne doit-on jamais versionner le dossier `.venv/` dans Git, et quels fichiers doit-on versionner à la place pour qu'un collègue recrée le même environnement ?
2. Quelle différence existe-t-il entre une liste de **dépendances directes** (`pyproject.toml`) et un **fichier de verrouillage** (*lockfile*) ?
3. Dans quel scénario ML un outil comme `conda` / `mamba` peut-il être plus confortable que `venv` + `pip` seul ?

### Mini-exercice pratique

Modifiez [`exercises/dependency_audit.py`](exercises/dependency_audit.py) pour améliorer `audit_requirements` :
- gérez les **commentaires en fin de ligne** (par exemple `"numpy==1.26.4  # calcul matriciel"`) afin qu'ils ne soient pas classés comme invalides ;
- ajoutez `"numpy==1.26.4  # calcul matriciel"` et `"scipy~=1.14.0"` dans `sample_requirements`, puis relancez le script pour vérifier le rapport.

---

## 6. À retenir

- Un **environnement virtuel** isole les dépendances de chaque projet pour éviter les conflits entre bibliothèques et protéger le Python du système.
- Le module standard `venv` (`python3 -m venv .venv`) suffit pour démarrer ; des outils comme **`uv`**, **`conda`/`mamba`** ou **`Poetry`** apportent en plus gestion de version Python, vitesse ou dépendances non-Python.
- Ne commitez jamais `.venv/` dans Git : versionnez uniquement les manifests (`pyproject.toml`, `requirements.txt`) et le fichier de verrouillage.
- Distinguez **dépendances directes** (bornes souples) et **versions figées** (`==` / lockfile) pour garantir la reproductibilité de vos entraînements ML.
- Vérifiez toujours quel interpréteur Python est actif (`which python`, `python -m pip`, `sys.prefix != sys.base_prefix`).

---

## Références

- Documentation officielle Python — Module `venv` (*Creation of virtual environments*) : https://docs.python.org/3/library/venv.html
- Python Packaging User Guide (PyPA) — *Installing Packages* et *Writing your `pyproject.toml`* : https://packaging.python.org/
- Documentation officielle `pip` : https://pip.pypa.io/en/stable/
- Semantic Versioning 2.0.0 : https://semver.org/
