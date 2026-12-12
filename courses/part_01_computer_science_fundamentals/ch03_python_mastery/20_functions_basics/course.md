# 3.20. Créer et appeler des fonctions : paramètres, arguments et valeur de retour (`return` vs `print`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3D : Fonctions et organisation
- **Point du sommaire** : `3.20. Créer et appeler des fonctions : paramètres, arguments et valeur de retour (`return` vs `print`)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imagine que tu écrives un script d'évaluation de modèle de Machine Learning et que tu doives calculer l'accuracy sur le jeu d'entraînement, puis sur le jeu de validation, puis sur le jeu de test. Sans fonctions, tu copierais-collerais la même boucle `for` trois fois. Le jour où tu corriges un bug ou ajoutes une vérification, tu dois penser à modifier les trois endroits — et tu finiras inévitablement par en oublier un.

Une **fonction** est une « brique réutilisable » à laquelle on donne un nom clair, des **entrées** (les données à traiter) et une **sortie** (le résultat produit). Elle applique le principe **DRY** (*Don't Repeat Yourself*) : on écrit la logique une seule fois, on la teste une fois, et on l'appelle autant de fois que nécessaire.

La nuance fondamentale à maîtriser dès le départ concerne la sortie : **`print()` affiche un texte pour l'humain dans la console, tandis que `return` renvoie une vraie valeur au programme** pour qu'elle puisse être stockée, comparée ou réutilisée dans un calcul suivant.

---

## 2. Explication structurée

### Anatomie d'une fonction en Python

Une fonction se définit avec le mot-clé `def`, suivi de son nom (en `snake_case` selon la convention PEP 8), d'une liste de **paramètres** entre parenthèses, de deux-points `:`, puis d'un bloc indenté :

```text
def nom_fonction(parametre_1, parametre_2):   <-- En-tête (signature)
    """Docstring décrivant le rôle."""        <-- Documentation
    resultat = ...                            <-- Corps de la fonction
    return resultat                           <-- Valeur de retour
```

### Paramètres vs Arguments

En ingénierie logicielle, il est utile de distinguer ces deux termes souvent confondus :

| Terme | Où il apparaît | Définition | Exemple |
| :--- | :--- | :--- | :--- |
| **Paramètre** | Dans la **définition** (`def`) | Variable locale qui recevra une valeur lors de l'appel. | `def compute_accuracy(y_true, y_pred):` → `y_true`, `y_pred` |
| **Argument** | Dans l'**appel** de la fonction | Valeur concrète transmise à la fonction au moment de l'exécution. | `compute_accuracy(labels, predictions)` → `labels`, `predictions` |

### `return` vs `print` : la différence cruciale

C'est l'une des confusions les plus fréquentes chez les débutants en Python :

| Critère | `return valeur` | `print(valeur)` |
| :--- | :--- | :--- |
| **Rôle** | Renvoie un objet Python à l'appelant et **termine immédiatement** la fonction. | Affiche une représentation textuelle sur la sortie standard (`stdout`). |
| **Réutilisabilité** | La valeur peut être stockée dans une variable (`acc = f(...)`), testée (`assert`), ou passée à une autre fonction. | Ne renvoie rien (`print` retourne `None`) ; impossible de faire un calcul sur ce qui a été affiché. |
| **Usage en ingénierie ML** | Toute logique de calcul (prétraitement, métriques, inférence). | Journalisation (*logging*), affichage de résultats dans l'interface ou le script principal. |

Deux règles importantes sur `return` :
1. **Retour implicite de `None`** : si une fonction atteint la fin de son corps sans rencontrer de `return` (ou avec un `return` seul), Python renvoie automatiquement `None`.
2. **Retour multiple** : écrire `return a, b, c` renvoie en réalité un **tuple** `(a, b, c)`, que l'appelant peut immédiatement déballer (*unpacking*) : `x, y, z = ma_fonction()`.

### Fonctions pures vs effets de bord

En conception logicielle (et particulièrement dans les pipelines de données), on privilégie autant que possible les **fonctions pures** :
- Pour les mêmes arguments en entrée, elles renvoient toujours le même résultat.
- Elles ne modifient pas d'état extérieur (pas de mutation surprise d'une liste passée en argument, pas d'écriture fichier cachée).

Une fonction pure est beaucoup plus facile à comprendre, à déboguer et à tester unitairement.

---

## 3. Pratique / Code

Le script [`exercises/metrics_functions.py`](exercises/metrics_functions.py) compare une fonction qui retourne un score (`compute_accuracy`), une fonction qui se contente de l'afficher (`log_accuracy_only`), et une fonction à retour multiple (`summarize_predictions`).

```python
def compute_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    """Calcule la proportion de prédictions exactes entre y_true et y_pred."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("Les listes doivent être non vides et de même longueur.")

    correct = 0
    for truth, pred in zip(y_true, y_pred):
        if truth == pred:
            correct += 1
    return correct / len(y_true)


def log_accuracy_only(y_true: list[int], y_pred: list[int]) -> None:
    """Affiche le score mais ne renvoie rien (retourne implicitement None)."""
    score = compute_accuracy(y_true, y_pred)
    print(f"[LOG] Accuracy affichée : {score:.2%}")


def summarize_predictions(y_true: list[int], y_pred: list[int]) -> tuple[int, int, float]:
    """Retourne un tuple (nb_corrects, total, accuracy)."""
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    return correct, total, correct / total
```

Pour exécuter le script depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/20_functions_basics/exercises/metrics_functions.py"
```

Sortie réelle vérifiée :

```text
Accuracy retournée : 80.00% | Taux d'erreur : 20.00%
[LOG] Accuracy affichée : 80.00%
Valeur retournée par log_accuracy_only : None
Bilan : 4/5 prédictions correctes (80.00%)
```

Observe bien la troisième ligne : `log_accuracy_only` a bien affiché `80.00%` à l'écran, mais sa valeur de retour est `None`. Si tu essayais d'écrire `1.0 - log_accuracy_only(labels, predictions)`, Python lèverait une `TypeError`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Utiliser `print()` à la place de `return`** | La fonction retourne `None`, ce qui provoque des `TypeError` dès qu'on veut réutiliser le résultat dans un pipeline ou un test. | Séparer le **calcul** (qui fait `return`) de l'**affichage** (fait par l'appelant). |
| **Oublier les parenthèses à l'appel (`fn` au lieu de `fn()`)** | Sans parenthèses, Python référence l'objet fonction lui-même sans l'exécuter. | Vérifier qu'on appelle bien la fonction avec `(...)`, sauf lorsqu'on la passe volontairement comme objet (callback, clé de tri). |
| **Modifier une liste passée en argument sans le documenter** | Effet de bord silencieux : les données d'origine de l'appelant sont altérées à son insu (source fréquente de bugs en prétraitement). | Retourner une nouvelle liste/structure au lieu de muter l'entrée, ou nommer explicitement la fonction pour indiquer la mutation en place. |
| **Écrire une fonction « fourre-tout » de 150 lignes** | Difficile à lire, impossible à réutiliser partiellement et pénible à tester. | Appliquer le principe de responsabilité unique : une fonction = une tâche claire et nommable. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre un **paramètre** et un **argument** ? Donne un exemple concret.
2. Que renvoie une fonction Python qui ne contient aucune instruction `return` ? Que se passe-t-il si on tente d'additionner ce résultat avec `1` ?
3. Pourquoi est-il préférable qu'une fonction de métrique ML retourne un `float` plutôt que de faire `print()` ?

### Mini-exercice pratique

Ajoute dans [`exercises/metrics_functions.py`](exercises/metrics_functions.py) une fonction `compute_precision(y_true: list[int], y_pred: list[int]) -> float` pour une classification binaire (`0` ou `1`) :
- La précision vaut $\frac{\text{TP}}{\text{TP} + \text{FP}}$, où `TP` (*True Positives*) est le nombre de cas où `y_true == 1` et `y_pred == 1`, et `FP` (*False Positives*) le nombre de cas où `y_true == 0` et `y_pred == 1`.
- Gère le cas limite où le modèle ne prédit aucun `1` (`TP + FP == 0`) en retournant `0.0` (évite une `ZeroDivisionError`).
- Vérifie ta fonction sur `[1, 0, 1, 1, 0]` et `[1, 0, 0, 1, 0]` (résultat attendu : `1.0`).

---

## 6. À retenir

- Une fonction regroupe une logique réutilisable définie par `def nom(parametres):` et appelée avec des arguments concrets.
- **`return` renvoie une valeur exploitable par le code** et interrompt immédiatement la fonction ; **`print()` ne fait qu'afficher du texte** pour l'humain.
- En l'absence de `return`, toute fonction Python retourne implicitement `None`.
- On peut retourner plusieurs valeurs d'un coup sous forme de tuple (`return a, b`), récupérables par *unpacking*.
- Privilégie des fonctions courtes, avec une responsabilité claire, des docstrings et sans effets de bord cachés.

---

## Références

- Documentation officielle Python 3 — *Tutoriel : Définir des fonctions* : https://docs.python.org/fr/3/tutorial/controlflow.html#defining-functions
- PEP 8 — *Style Guide for Python Code* (conventions de nommage des fonctions) : https://peps.python.org/pep-0008/
- PEP 257 — *Docstring Conventions* : https://peps.python.org/pep-0257/
