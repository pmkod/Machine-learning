# 2.6. Jupyter Notebook et JupyterLab

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 2 — Environnement de développement
- **Point du sommaire** : `2.6. Jupyter Notebook et JupyterLab` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imaginez que vous exploriez un jeu de données de plusieurs centaines de mégaoctets pour entraîner un modèle de Machine Learning. Si vous travaillez uniquement avec un script Python classique (`.py`), chaque fois que vous voulez modifier la couleur d'un graphique ou tester un nouveau calcul statistique, vous devez **ré-exécuter tout le programme depuis le début** — y compris le chargement lent des données.

Un **notebook Jupyter** résout ce problème en découpant votre travail en **cellules indépendantes** qui partagent la même mémoire vive. Vous chargez les données une seule fois dans la cellule 1, puis vous itérez rapidement dans les cellules suivantes en visualisant immédiatement les tableaux, les graphiques et vos notes explicatives au même endroit.

C'est un **environnement d'exécution interactif** réunissant code, sorties visuelles et documentation Markdown : adapté à l'exploration, à la visualisation et au prototypage, mais qui demande de la discipline dès qu'il s'agit de reproductibilité et de mise en production.

---

## 2. Explication structurée

### Architecture : navigateur, serveur et noyau (*kernel*)

Jupyter fonctionne selon une architecture client-serveur en trois composants :

```text
[ Navigateur Web (UI) ] <--(HTTP / WebSocket)--> [ Serveur Jupyter ] <--(ZeroMQ)--> [ Noyau / Kernel Python (IPython) ]
   Edition des cellules                           Lit/écrit les .ipynb               Exécute le code et garde
   Affichage des sorties                          Gère les sessions                  les variables en RAM
```

- **Le navigateur** affiche l'interface utilisateur (cellules de code, texte Markdown, graphiques).
- **Le serveur Jupyter** sert l'interface, accède au système de fichiers et relie le navigateur aux noyaux.
- **Le noyau (*kernel*)** est un processus Python persistant (propulsé par **IPython**) qui exécute votre code et conserve l'état des variables en mémoire tant qu'il n'est pas redémarré.

### Anatomie d'un fichier `.ipynb`

Un fichier `.ipynb` n'est pas un script Python : c'est un **fichier JSON** conforme à la spécification `nbformat`. Il stocke :
- une liste de **cellules** (`code`, `markdown` ou `raw`),
- pour chaque cellule de code : le code source (`source`), son **compteur d'exécution** (`execution_count`, par exemple `1`, `2`, ou `null` si jamais exécutée) et ses **sorties** (`outputs` : texte, erreurs, tableaux HTML, images encodées en base64),
- des **métadonnées** (nom du noyau, version du langage).

### Jupyter Notebook vs JupyterLab

Les deux interfaces utilisent exactement le même format de fichier `.ipynb` et les mêmes noyaux, mais l'ergonomie diffère :

| Critère | **Jupyter Notebook** (interface classique / v7) | **JupyterLab** |
| :--- | :--- | :--- |
| **Philosophie** | Centré sur un document unique à la fois | Espace de travail modulaire proche d'un IDE |
| **Multi-vues** | Un onglet navigateur par notebook | Onglets multiples et panneaux côte à côte dans la même fenêtre |
| **Outils intégrés** | Explorateur de fichiers basique | Explorateur, terminal, éditeur de scripts `.py`, visionneuse CSV/Markdown |
| **Extensibilité** | Extensions ciblées | Architecture modulaire riche (débogueur, table des matières, Git) |
| **Recommandation** | Prise en main rapide ou présentation simple | **Standard recommandé** pour le travail quotidien en data science / ML |

> **Remarque pratique** : on peut aussi éditer et exécuter des fichiers `.ipynb` directement dans **VS Code** via l'extension officielle Jupyter, ce qui combine l'ergonomie d'un IDE logiciel (Git, linter, débogueur) avec l'interactivité des notebooks.

### Commandes magiques IPython utiles en ML

Dans une cellule Jupyter, les commandes commençant par `%` (ligne) ou `%%` (cellule entière) offrent des raccourcis puissants :

- `%timeit expr` / `%%time` : mesurer le temps d'exécution d'une opération ou d'une cellule.
- `%pip install <paquet>` : installer un paquet **dans le noyau actif** (préférable à `!pip install`).
- `%load_ext autoreload` suivi de `%autoreload 2` : recharger automatiquement les modules `.py` externes modifiés sans redémarrer le noyau.
- `%%writefile script.py` : écrire le contenu d'une cellule dans un fichier `.py`.

### Place du notebook dans un workflow d'ingénierie ML

En ingénierie, un notebook n'est **pas** le livrable final d'un système en production :
1. **Exploration & prototypage** : analyse exploratoire (EDA), visualisations, premiers tests d'hypothèses dans `notebooks/`.
2. **Factorisation** : dès qu'une fonction de prétraitement ou d'entraînement devient stable, on la déplace dans un module Python réutilisable (`src/`) que le notebook importe.
3. **Production & tests** : les pipelines finaux s'exécutent via des scripts `.py` versionnés, testés et automatisés.

---

## 3. Pratique / Code

Pour comprendre concrètement la structure JSON d'un `.ipynb` et son principal risque d'ingénierie (**l'exécution hors ordre**), le script [`exercises/notebook_audit.py`](exercises/notebook_audit.py) construit un mini-notebook conforme au format `nbformat` 4 et l'audite.

```python
import json
from typing import Any


def audit_notebook(notebook: dict[str, Any]) -> dict[str, Any]:
    """Analyse un notebook (dictionnaire JSON) et retourne un rapport d'anomalies."""
    cells = notebook.get("cells", [])
    code_cells = markdown_cells = cells_with_outputs = 0
    unexecuted_indices: list[int] = []
    out_of_order_indices: list[int] = []
    last_exec_count = 0

    for idx, cell in enumerate(cells):
        cell_type = cell.get("cell_type")
        if cell_type == "markdown":
            markdown_cells += 1
        elif cell_type == "code":
            code_cells += 1
            exec_count = cell.get("execution_count")
            if cell.get("outputs"):
                cells_with_outputs += 1
            if exec_count is None:
                unexecuted_indices.append(idx)
            else:
                if exec_count <= last_exec_count:
                    out_of_order_indices.append(idx)
                last_exec_count = exec_count

    return {
        "total_cells": len(cells),
        "code_cells": code_cells,
        "markdown_cells": markdown_cells,
        "unexecuted_indices": unexecuted_indices,
        "out_of_order_indices": out_of_order_indices,
        "cells_with_outputs": cells_with_outputs,
        "is_reproducible_order": not unexecuted_indices and not out_of_order_indices,
    }
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/06_jupyter_notebook_and_lab/exercises/notebook_audit.py"
```

Sortie réelle vérifiée :

```text
=== Rapport d'audit du notebook ===
Cellules totales      : 4
  - Code              : 3
  - Markdown          : 1
Cellules avec sorties : 1
Cellules non exécutées: [3]
Cellules hors ordre   : [2]
Ordre reproductible ? : False
```

**Ce que cet exemple montre :**
- La cellule d'indice `1` a été ré-exécutée en 4e position (`execution_count: 4`) après la cellule d'indice `2` (`execution_count: 2`). Les sorties affichées dans la cellule `2` ne reflètent donc plus l'état actuel de la cellule `1` : c'est un cas classique d'**état caché**.
- La cellule `3` n'a jamais été exécutée (`execution_count: None`), donc rien ne prouve qu'elle fonctionne sans erreur.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Exécution hors ordre (*hidden state*)** | Une variable modifiée ou supprimée reste en mémoire dans le noyau ; le notebook fonctionne « maintenant » mais échoue dès qu'un collègue l'exécute de haut en bas. | Exécuter systématiquement **Restart Kernel and Run All Cells** avant de valider ou partager un notebook. |
| **Tout coder dans un notebook géant** | Impossible d'écrire des tests unitaires propres, de réutiliser les fonctions ailleurs ou de faire des revues de code lisibles. | Garder les notebooks courts pour l'exploration et extraire la logique stable dans des modules `.py`. |
| **Commiter des sorties lourdes dans Git** | Les images base64 et logs gonflent le dépôt et rendent les `git diff` illisibles. | Effacer les sorties avant commit (`jupyter nbconvert --clear-output` ou `nbstripout`) ou synchroniser avec des scripts via Jupytext. |
| **Utiliser `!pip install` au lieu de `%pip install`** | `!pip` appelle un shell externe qui peut pointer vers un autre environnement Python que celui du noyau actif. | Toujours utiliser la commande magique `%pip install` (ou installer depuis le terminal dans le `venv` actif). |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence de rôle entre le **serveur Jupyter** et le **noyau (*kernel*)** ? Que se passe-t-il pour vos variables en mémoire si vous redémarrez le noyau ?
2. Pourquoi un fichier `.ipynb` pose-t-il souvent des difficultés lors des revues de code avec Git par rapport à un fichier `.py` ?
3. Expliquez ce qu'est le problème d'**état caché (*hidden state*)** et quelle action simple permet de vérifier qu'un notebook en est exempt.

### Mini-exercice pratique

Modifiez [`exercises/notebook_audit.py`](exercises/notebook_audit.py) pour ajouter une nouvelle vérification dans `audit_notebook` :
- détecter les cellules de code qui contiennent `!pip` (et recommander `%pip` à la place), en renvoyant une clé `shell_pip_indices` dans le rapport ;
- ajoutez une cellule de test contenant `"!pip install scikit-learn\n"` dans `build_sample_notebook()` et vérifiez que votre auditeur la signale correctement.

---

## 6. À retenir

- Un notebook Jupyter associe **code exécutable, texte Markdown et sorties visuelles** autour d'un **noyau persistant** qui garde les variables en mémoire.
- **JupyterLab** est l'interface moderne recommandée (multi-onglets, terminal, explorateur de fichiers), compatible avec le même format `.ipynb` que Jupyter Notebook.
- Un fichier `.ipynb` est un **document JSON** (`nbformat`) contenant les cellules, leurs compteurs d'exécution et leurs sorties.
- L'exécution non séquentielle crée un **état caché** : validez toujours un notebook avec **Restart Kernel and Run All**.
- En ingénierie ML, les notebooks servent à **explorer et communiquer** ; la logique réutilisable et de production doit être factorisée dans des modules `.py` testés.

---

## Références

- Project Jupyter — Documentation officielle de JupyterLab : https://jupyterlab.readthedocs.io/
- Project Jupyter — Documentation officielle de `nbformat` (spécification du format `.ipynb`) : https://nbformat.readthedocs.io/
- IPython — Documentation officielle des commandes magiques (*Built-in magic commands*) : https://ipython.readthedocs.io/en/stable/interactive/magics.html
