# 3.2. Exécuter son premier programme Python (mode interactif, script `.py` et notebook)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3A : Premiers pas
- **Point du sommaire** : `3.2. Exécuter son premier programme Python (mode interactif, script `.py` et notebook)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Vous venez d'installer Python et de comprendre son rôle (voir `2.4` et `3.1`), mais où taper réellement votre code et comment le lancer ? En pratique, un ingénieur ML n'exécute pas toujours Python de la même façon selon son objectif :
- Pour tester rapidement une petite formule ou vérifier un comportement en 10 secondes, ouvrir un fichier complet est trop lourd : on utilise le **mode interactif (REPL)**.
- Pour explorer des données, afficher des graphiques et documenter ses expériences étape par étape, on utilise un **notebook** (`.ipynb`, Jupyter / Colab).
- Pour construire un programme fiable, réutilisable, testable et versionnable proprement avec Git, on écrit un **script `.py`**.

Savoir choisir le bon mode d'exécution dès le début vous fera gagner beaucoup de temps et évitera une erreur très répandue chez les débutants en ML : tout laisser dans des notebooks impossibles à reproduire.

---

## 2. Explication structurée

### Mode 1 : Le mode interactif (REPL)

**REPL** signifie *Read – Eval – Print – Loop* (Lire – Évaluer – Afficher – Boucler). En tapant `python3` (sans nom de fichier) dans le terminal, vous entrez dans une session interactive repérable par l'invite `>>>` :

```text
$ python3
>>> 2 + 3 * 4
14
>>> print("Bonjour Python !")
Bonjour Python !
>>> exit()
```

- **Avantage** : retour immédiat ligne par ligne, idéal comme calculatrice scientifique ou pour tester une fonction.
- **Limite** : tout ce que vous tapez disparaît dès que vous fermez le terminal (`exit()` ou `Ctrl+D` sous macOS/Linux, `Ctrl+Z` puis Entrée sous Windows).

### Mode 2 : Le script Python (fichier `.py`)

Un **script** est un simple fichier texte enregistré avec l'extension `.py` (par exemple `first_program.py`). On l'édite dans un éditeur de code comme VS Code (`2.5`), puis on l'exécute depuis le terminal :

```bash
python3 chemin/vers/mon_script.py
```

- L'interpréteur exécute le fichier **de haut en bas**, de manière déterministe et reproductible.
- Le code est sauvegardé, facile à relire, à tester automatiquement et à suivre avec Git (`2.9`).
- **Remarque importante** : dans un script `.py`, écrire simplement `2 + 3` calcule le résultat mais **n'affiche rien** à l'écran. Il faut utiliser `print(2 + 3)` (contrairement au REPL ou à la dernière ligne d'une cellule de notebook).

### Mode 3 : Le notebook (`.ipynb`, Jupyter / Colab)

Un **notebook** (vu en `2.6` et `2.7`) découpe votre travail en **cellules** indépendantes :
- des cellules de **code** Python exécutables à la demande ;
- des cellules de **Markdown** pour expliquer vos hypothèses, formules et observations.

Les résultats (tableaux, graphiques, texte) s'affichent directement sous chaque cellule. En revanche, comme on peut exécuter les cellules dans le désordre, l'état de la mémoire peut devenir incohérent si l'on n'est pas rigoureux.

### Comparatif : quel mode choisir en ingénierie ML ?

| Critère | Mode interactif (REPL) | Script `.py` | Notebook (`.ipynb`) |
| :--- | :--- | :--- | :--- |
| **Sauvegarde du code** | Non (éphémère) | Oui (fichier texte simple) | Oui (format JSON complexe) |
| **Ordre d'exécution** | Ligne par ligne | Strictement de haut en bas | Libre (risque d'état caché) |
| **Usage idéal en ML** | Test express d'une expression ou d'une API | Pipelines, entraînement, tests, mise en production | Exploration de données (EDA), graphiques, prototypage |
| **Compatibilité Git** | Aucune | Excellente (*diffs* propres) | Moyenne (sorties JSON verbeuses) |

### L'encodage et l'exécution propre depuis le terminal

En Python 3, l'encodage par défaut des fichiers `.py` est **UTF-8**, ce qui permet d'utiliser sans problème les accents français dans les chaînes de caractères et les commentaires. Pensez simplement à enregistrer votre fichier en UTF-8 dans VS Code (c'est le réglage par défaut) et à vérifier que vous lancez le bon interpréteur (notamment celui de votre environnement virtuel, voir `2.8`).

---

## 3. Pratique / Code

Voici un premier script complet, propre et reproductible. Il affiche un message, la version de Python utilisée, puis réalise un calcul simple de durée d'entraînement.

Le fichier exécutable se trouve dans [`exercises/first_program.py`](exercises/first_program.py).

```python
"""Démonstration 3.2 : premier script Python reproductible."""

import sys

# Informations sur l'environnement d'exécution
python_version = sys.version.split()[0]

print("Bonjour depuis mon premier script Python !")
print(f"Version de Python exécutée : {python_version}")

# Petit calcul concret : estimation du temps d'entraînement d'un modèle
nombre_epoques = 5
secondes_par_epoque = 12
temps_total_secondes = nombre_epoques * secondes_par_epoque

print(
    f"Temps estimé pour {nombre_epoques} époques "
    f"({secondes_par_epoque} s/époque) : {temps_total_secondes} secondes."
)
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/02_first_python_program/exercises/first_program.py"
```

Sortie vérifiée (la version exacte dépend de votre environnement Python) :

```text
Bonjour depuis mon premier script Python !
Version de Python exécutée : 3.14.7
Temps estimé pour 5 époques (12 s/époque) : 60 secondes.
```

**Ce que cet exemple montre :**
- Un script `.py` peut être relancé à tout moment avec exactement le même résultat.
- Afficher la version de Python utilisée est un bon réflexe pour diagnostiquer un problème d'environnement (par exemple si `python3` ne pointe pas vers le bon environnement virtuel).

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier `print()` dans un script `.py`** | Contrairement au REPL ou à la dernière ligne d'une cellule Jupyter, une expression isolée comme `5 * 12` n'affiche rien dans un script. | Toujours utiliser `print(...)` (ou un logger plus tard) pour afficher un résultat dans un script. |
| **Exécuter les cellules d'un notebook dans le désordre** | Le notebook fonctionne uniquement grâce à une ancienne variable restée en mémoire (*hidden state*) et plante chez un collègue. | Avant de partager ou valider un notebook, toujours lancer **« Restart Kernel and Run All Cells »**. |
| **Oublier de sauvegarder le fichier `.py` avant de le lancer** | Le terminal exécute l'ancienne version du fichier et vous cherchez un bug qui n'existe plus. | Sauvegarder (`Cmd+S` / `Ctrl+S`) ou activer l'enregistrement automatique (*Auto Save*) dans VS Code. |
| **Lancer le mauvais interpréteur Python** | Un script fonctionne dans VS Code mais échoue dans le terminal (ou inversement) car deux installations différentes de Python sont utilisées. | Vérifier `which python3` (macOS/Linux) ou `sys.executable` et activer l'environnement virtuel du projet. |

---

## 5. Vérification

### Questions de compréhension

1. Dans quelles situations privilégies-tu le **mode interactif (REPL)**, un **notebook `.ipynb`** et un **script `.py`** ?
2. Pourquoi `5 * 12` affiche `60` dans le REPL mais n'affiche rien lorsqu'il est écrit seul sur une ligne d'un script `.py` ?
3. Quel risque spécifique existe dans un notebook Jupyter qui n'existe pas lors de l'exécution classique d'un script `.py` ?

### Mini-exercice pratique

1. Ouvre un terminal, lance le REPL (`python3`), calcule `128 * 32`, puis quitte proprement avec `exit()`.
2. Modifie [`exercises/first_program.py`](exercises/first_program.py) pour changer `nombre_epoques` à `10` et `secondes_par_epoque` à `15`, sauvegarde le fichier, puis relance-le depuis le terminal pour vérifier que le script affiche `150 secondes`.

---

## 6. À retenir

- Python s'exécute selon trois modes complémentaires : le **REPL** (tests rapides), le **notebook** (exploration et visualisation) et le **script `.py`** (code reproductible et production).
- Un script `.py` s'exécute strictement **de haut en bas** via `python3 mon_script.py` et exige `print()` pour afficher des valeurs.
- Les notebooks sont précieux en exploration de données, mais doivent toujours être rejoués de zéro (*Restart & Run All*) pour garantir la reproductibilité.
- En ingénierie ML, le workflow sain consiste souvent à **explorer en notebook**, puis à **migrer le code propre dans des scripts `.py`**.

---

## Références

- Documentation officielle Python — *Using the Python Interpreter* : https://docs.python.org/3/tutorial/interpreter.html
- Documentation officielle Python — *Command line and environment* : https://docs.python.org/3/using/cmdline.html
- Documentation officielle Jupyter — *Jupyter Notebook Documentation* : https://docs.jupyter.org/
