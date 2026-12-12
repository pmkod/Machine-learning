# 2.5. Visual Studio Code

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 2 — Environnement de développement
- **Point du sommaire** : `2.5. Visual Studio Code` (`sources/table_of_contents.md`)

---

## 1. Intuition

Vous pourriez écrire du code Python dans un éditeur de texte basique (Bloc-notes, TextEdit) et le lancer dans un terminal séparé. Mais dès qu'un projet dépasse une cinquantaine de lignes, cela devient pénible : fautes de frappe détectées trop tard, imports cassés, navigation pénible entre fichiers et débogage à coups de `print()` partout.

**Visual Studio Code (VS Code)** est un éditeur de code gratuit, léger, multiplateforme et extensible qui combine le meilleur des deux mondes : la rapidité d'un éditeur moderne et, grâce à ses extensions, la puissance d'un **IDE** (*Integrated Development Environment*) complet — coloration syntaxique, auto-complétion intelligente, terminal intégré, gestion Git, notebooks Jupyter et **débogueur pas à pas**.

---

## 2. Explication structurée

### L'anatomie d'un poste de travail VS Code efficace

```text
+--------+-------------------------------------------+---------------------+
| Barre  |  Éditeur (code .py, notebooks .ipynb)     |                     |
| d'act. |                                           |  Inspection /       |
| (Fich.,|  [ Points d'arrêt ]  def train(): ...     |  Variables /        |
|  Rech.,+-------------------------------------------+  Pile d'appels      |
|  Git,  |  Terminal intégré (zsh/bash + .venv)      |  (en mode Debug)    |
|  Debug)|  $ python3 src/train.py                   |                     |
+--------+-------------------------------------------+---------------------+
| Barre d'état : [ Branche Git ]   [ Interpréteur Python (.venv) ]   UTF-8 |
+--------------------------------------------------------------------------+
```

### Les 5 fonctionnalités indispensables pour un ingénieur ML

1. **Sélection de l'interpréteur Python**
   - Ouvrez la **Palette de commandes** (`Cmd+Shift+P` sur macOS / `Ctrl+Shift+P` sur Windows/Linux) → `Python: Select Interpreter`.
   - Choisissez **explicitement** le Python de votre environnement virtuel (`.venv/bin/python`). Sans cela, VS Code soulignera vos imports en rouge même s'ils sont installés dans `.venv`.

2. **Extensions essentielles (rester sobre)**
   - **Python** (Microsoft) + **Pylance** : auto-complétion, vérification de types, navigation vers la définition (`F12` ou `Cmd/Ctrl + Clic`).
   - **Jupyter** (Microsoft) : ouvrir et exécuter des notebooks `.ipynb` directement dans VS Code avec le même interpréteur `.venv`.
   - **Ruff** (ou **Black** / **Flake8**) : formatage automatique conforme à PEP 8 et détection immédiate d'erreurs statiques (variables inutilisées, imports morts) dès la sauvegarde.

3. **Le débogueur intégré (bien supérieur aux `print()`)**
   - Cliquez dans la marge gauche d'une ligne pour poser un **point d'arrêt** (*breakpoint*, rond rouge).
   - Lancez via `F5` (ou *Run and Debug*) : l'exécution se met en pause sur la ligne.
   - Vous pouvez alors :
     - **inspecter toutes les variables** en mémoire à cet instant précis ;
     - avancer ligne par ligne (**Step Over**, `F10`), entrer dans une fonction (**Step Into**, `F11`) ou continuer (**Continue**, `F5`) ;
     - évaluer des expressions Python à la volée dans la **Debug Console**.

4. **Paramètres Utilisateur vs Espace de travail (*Workspace*)**
   - **User Settings** : préférences personnelles globales (thème, taille de police, raccourcis).
   - **Workspace Settings** (`.vscode/settings.json` dans le dossier du projet) : règles propres au projet (interpréteur par défaut, formateur, longueur de ligne, activation de `pytest`).

5. **Raccourcis clavier qui changent le quotidien**

| Action | macOS | Windows / Linux |
| :--- | :--- | :--- |
| **Palette de commandes** (tout trouver) | `Cmd + Shift + P` | `Ctrl + Shift + P` |
| **Ouvrir un fichier par son nom** | `Cmd + P` | `Ctrl + P` |
| **Ouvrir / fermer le terminal intégré** | ``Ctrl + ` `` | ``Ctrl + ` `` |
| **Recherche globale dans le projet** | `Cmd + Shift + F` | `Ctrl + Shift + F` |
| **Aller à la définition d'une fonction** | `F12` | `F12` |
| **Renommer un symbole partout proprement** | `F2` | `F2` |

---

## 3. Pratique / Code

Le script [`exercises/vscode_workspace_config.py`](exercises/vscode_workspace_config.py) remplit deux rôles :
1. Il génère et affiche un exemple minimal et propre de `.vscode/settings.json` pour un projet Python/ML.
2. Il fournit une petite fonction `normalize_scores()` conçue pour vous entraîner à poser un **point d'arrêt** et à inspecter les variables dans le débogueur VS Code.

Extrait clé :

```python
def normalize_scores(scores: list[float]) -> list[float]:
    """Normalise une liste de scores dans [0, 1] via normalisation min-max."""
    if not scores:
        return []

    min_val = min(scores)
    max_val = max(scores)
    span = max_val - min_val
    if span == 0:
        return [0.0 for _ in scores]

    return [round((score - min_val) / span, 4) for score in scores]
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/05_vs_code/exercises/vscode_workspace_config.py"
```

Sortie réelle vérifiée :

```text
=== Exemple de .vscode/settings.json recommandé ===
{
  "python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python",
  "python.terminal.activateEnvironment": true,
  "editor.formatOnSave": true,
  "editor.rulers": [
    88,
    100
  ],
  "files.trimTrailingWhitespace": true,
  "files.insertFinalNewline": true,
  "python.testing.pytestEnabled": true
}

=== Test de la fonction cible pour le débogueur ===
Scores bruts      : [12.0, 15.5, 18.0, 20.0]
Scores normalisés : [0.0, 0.4375, 0.75, 1.0]
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Ouvrir un seul fichier `.py` au lieu du dossier racine du projet** | Les chemins relatifs, les imports entre modules et la détection de `.venv` échouent. | Toujours ouvrir le **dossier racine du projet** (*File → Open Folder* ou `code .`). |
| **Mauvais interpréteur sélectionné dans la barre d'état** | Le linter signale des erreurs d'import inexistantes ou le terminal exécute le mauvais Python. | Vérifier en bas à droite que VS Code pointe bien vers `.venv`. |
| **Déboguer uniquement avec des `print()`** | Lent, pollue le code et risque d'oublier des `print()` de debug en production. | Prendre l'habitude d'utiliser le débogueur VS Code (points d'arrêt + inspection de variables). |
| **Installer 40 extensions inutiles** | Ralentit l'éditeur et crée des conflits entre formateurs/linters. | Garder un socle minimal fiable : `Python`, `Pylance`, `Jupyter` et un formateur/linter unique (ex. `Ruff`). |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre les paramètres **User** et **Workspace** (`.vscode/settings.json`) dans VS Code ?
2. Pourquoi faut-il ouvrir le dossier racine du projet dans VS Code plutôt qu'un fichier `.py` isolé ?
3. Cite deux avantages concrets du débogueur intégré par rapport à l'ajout de `print()` dans le code.

### Mini-exercice pratique

Ouvre [`exercises/vscode_workspace_config.py`](exercises/vscode_workspace_config.py) dans VS Code :
1. Pose un **point d'arrêt** sur la ligne `scaled = (score - min_val) / span` dans `normalize_scores`.
2. Lance le fichier en mode **Debug** (`F5` → *Python File*).
3. À chaque itération de la boucle, utilise **Step Over (`F10`)** et observe l'évolution des variables `score`, `scaled` et `normalized` dans le panneau *Variables*.
4. Ajoute ensuite un second test dans le bloc `if __name__ == "__main__":` avec des scores tous égaux (`[5.0, 5.0, 5.0]`) et vérifie que le cas limite `span == 0` évite toute division par zéro.

---

## 6. À retenir

- **VS Code** est un éditeur extensible devenu un standard de fait pour le développement Python et Machine Learning.
- Ouvrez toujours le **dossier racine** du projet et sélectionnez explicitement l'**interpréteur `.venv`** via `Python: Select Interpreter`.
- Un socle minimal d'extensions (`Python`, `Pylance`, `Jupyter`, `Ruff`) suffit pour obtenir auto-complétion, linting, formatage automatique et support des notebooks.
- Maîtriser le **débogueur pas à pas** (points d'arrêt, inspection des variables, *Step Over / Step Into*) fait gagner un temps considérable sur les bugs de données et de dimensions en ML.
- Quelques raccourcis clés (`Cmd/Ctrl+Shift+P`, `Cmd/Ctrl+P`, `F12`, `F2`, ``Ctrl+` ``) rendent la navigation rapide et fluide.

---

## Références

- Documentation officielle Visual Studio Code : *Getting Started with Python in VS Code* (`code.visualstudio.com/docs/python/python-tutorial`).
- Documentation officielle Visual Studio Code : *Python debugging in VS Code* (`code.visualstudio.com/docs/python/debugging`) et *User and Workspace Settings* (`code.visualstudio.com/docs/getstarted/settings`).
- PEP 8 — *Style Guide for Python Code* (`peps.python.org/pep-0008/`).
