# 3.4. Variables et affectation : stocker et réutiliser des données en mémoire

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3A : Premiers pas
- **Point du sommaire** : `3.4. Variables et affectation : stocker et réutiliser des données en mémoire` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imaginez que vous entraînez un modèle avec un taux d'apprentissage (*learning rate*) de `0.01`, un jeu de données de `1000` exemples et des lots (*batches*) de `50`. Si vous écrivez ces nombres bruts un peu partout dans votre programme, deux problèmes apparaissent immédiatement :
1. Impossible de savoir en relisant le code ce que représente `50` ou `0.01`.
2. Si vous voulez tester `batch_size = 32`, vous devez retrouver et modifier chaque occurrence à la main, au risque d'en oublier une.

Une **variable** résout ce problème : c'est un **nom** donné à une valeur stockée en mémoire (RAM) afin de la réutiliser, la mettre à jour et rendre le programme lisible.

En Python, une variable ne contient pas directement la valeur : c'est un **nom lié par référence à un objet alloué en mémoire**. Comprendre ce mécanisme de référence dès maintenant vous évitera des erreurs fréquentes avec les objets mutables comme les listes et les tableaux NumPy.

---

## 2. Explication structurée

### Syntaxe de l'affectation (`=`)

En Python, l'opérateur `=` signifie **« affecter »** (associer un nom à une valeur), et **non** « est égal à » (qui s'écrit `==`, voir `3.6`) :

```python
learning_rate = 0.01
num_epochs = 10
```

Python évalue **d'abord** l'expression à droite du `=`, puis attache le nom à gauche au résultat obtenu. C'est pourquoi une instruction comme celle-ci est parfaitement valide en programmation (alors qu'elle serait absurde en mathématiques) :

```python
learning_rate = learning_rate * 0.5  # Lit l'ancienne valeur (0.01), calcule 0.005, puis réaffecte le nom
```

On peut également utiliser l'**affectation augmentée** : `learning_rate *= 0.5` (ou `compteur += 1`).

### Le modèle mémoire de Python : noms et objets

Quand vous exécutez :

```python
best_score = 0.91
current_score = best_score
```

Python ne crée pas forcément deux copies indépendantes de `0.91`. Les deux noms pointent vers le **même objet** en mémoire (vérifiable avec la fonction intégrée `id()`, qui renvoie l'identifiant unique de l'objet) :

```text
best_score     ──┐
                 ├──▶ [ objet float : 0.91 ]
current_score  ──┘
```

Si vous réaffectez ensuite `current_score = 0.94`, le nom `current_score` référence simplement un nouvel objet `float`, **sans modifier** l'objet référencé par `best_score` :

```text
best_score     ────▶ [ objet float : 0.91 ]
current_score  ────▶ [ objet float : 0.94 ]
```

*(Nous approfondirons les conséquences de ce modèle sur les objets modifiables comme les listes au point `3.15`.)*

### Typage dynamique

Contrairement à C ou Java, vous n'avez pas à déclarer le type d'une variable avant de l'utiliser : le type est porté par **l'objet** en mémoire, pas par le nom. Une variable peut même être réaffectée à un objet d'un autre type (même si, en ingénierie, changer le type d'une même variable en cours de route nuit à la lisibilité).

### Affectation multiple et échange de valeurs

Python autorise des écritures concises et très idiomatiques :

```python
# Affectation multiple
train_ratio, val_ratio = 0.8, 0.2

# Échange direct de deux variables (sans variable temporaire)
train_ratio, val_ratio = val_ratio, train_ratio
```

### Règles de nommage et conventions (PEP 8)

**Règles strictes (imposées par Python, sinon `SyntaxError`) :**
- Un nom peut contenir des lettres, des chiffres et le tiret bas (`_`).
- Il **ne peut pas commencer par un chiffre** (`1er_score` est invalide).
- Il est **sensible à la casse** (`score` et `Score` sont deux variables distinctes).
- Il ne peut pas être un mot-clé réservé de Python (`if`, `for`, `class`, `return`, `True`, `None`, etc.).

**Conventions d'ingénieur (PEP 8) :**

| Élément | Convention | Bon exemple | À éviter |
| :--- | :--- | :--- | :--- |
| **Variable courante** | `snake_case` (minuscules + `_`) | `batch_size`, `validation_loss` | `batchSize`, `x1`, `data2` |
| **Constante (valeur fixe)** | `UPPER_SNAKE_CASE` | `SEED = 42`, `MAX_EPOCHS = 100` | `seed = 42` si la valeur ne doit jamais changer |
| **Clarté** | Explicite, avec unité si utile | `timeout_seconds`, `temperature_c` | `t`, `tmp`, `val` |

*Note* : Python n'empêche pas techniquement de modifier une variable en `MAJUSCULES`, mais cette convention signale aux autres développeurs qu'il s'agit d'une **constante** à ne pas réaffecter.

---

## 3. Pratique / Code

Ce script illustre la création de variables de configuration ML, leur réutilisation dans des calculs, la réaffectation, l'échange de valeurs et le fonctionnement des références en mémoire via `id()`.

Le fichier exécutable se trouve dans [`exercises/variables_memory.py`](exercises/variables_memory.py).

```python
"""Démonstration 3.4 : variables, affectation, réaffectation et références en mémoire."""

# 1. Constante par convention (MAJUSCULES) et variables d'hyperparamètres (snake_case)
SEED = 42
dataset_size = 1000
batch_size = 50
num_epochs = 10
learning_rate = 0.01

# 2. Réutilisation des variables dans des calculs
steps_per_epoch = dataset_size // batch_size
total_steps = steps_per_epoch * num_epochs

print("=== Configuration initiale ===")
print(f"SEED            = {SEED}")
print(f"steps_per_epoch = {steps_per_epoch}")
print(f"total_steps     = {total_steps}")
print(f"learning_rate   = {learning_rate}")

# 3. Réaffectation : on met à jour une variable existante (ex. decay du learning rate)
learning_rate = learning_rate * 0.5
print(f"\nAprès réduction : learning_rate = {learning_rate}")

# 4. Affectation multiple et échange de deux variables sans variable temporaire
train_ratio, val_ratio = 0.8, 0.2
print(f"\nAvant échange : train_ratio={train_ratio}, val_ratio={val_ratio}")
train_ratio, val_ratio = val_ratio, train_ratio
print(f"Après échange : train_ratio={train_ratio}, val_ratio={val_ratio}")

# 5. Modèle de référence en mémoire : deux noms peuvent pointer vers le même objet
best_score = 0.91
current_score = best_score
print("\n=== Références en mémoire ===")
print(f"Même objet au départ ? {id(best_score) == id(current_score)}")

# Réaffecter current_score crée une nouvelle liaison sans modifier best_score
current_score = 0.94
print(f"best_score    = {best_score}")
print(f"current_score = {current_score}")
print(f"Même objet après réaffectation ? {id(best_score) == id(current_score)}")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/04_variables_and_assignment/exercises/variables_memory.py"
```

Sortie vérifiée :

```text
=== Configuration initiale ===
SEED            = 42
steps_per_epoch = 20
total_steps     = 200
learning_rate   = 0.01

Après réduction : learning_rate = 0.005

Avant échange : train_ratio=0.8, val_ratio=0.2
Après échange : train_ratio=0.2, val_ratio=0.8

=== Références en mémoire ===
Même objet au départ ? True
best_score    = 0.91
current_score = 0.94
Même objet après réaffectation ? False
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Écraser une fonction intégrée Python (`list = ...`, `sum = ...`, `id = ...`)** | Le nom `sum` ne désigne plus la fonction Python mais votre variable ; tout appel ultérieur à `sum(...)` plantera. | Ne jamais utiliser le nom d'une fonction intégrée (*built-in*) comme nom de variable ; préférer `total_sum` ou `scores_list`. |
| **Utiliser des noms cryptiques (`a`, `b`, `df2`, `res`)** | Le code devient illisible au bout de 48 heures et favorise les bugs silencieux (ex. inverser `train` et `test`). | Choisir des noms descriptifs en `snake_case`, incluant l'unité si nécessaire (`latency_ms`, `train_size`). |
| **Confondre `=` (affectation) et `==` (comparaison)** | Écrire `=` dans une condition provoque une `SyntaxError`, et oublier la différence fausse la lecture du code. | Lire `=` mentalement comme « reçoit » et `==` comme « est égal à ». |
| **Utiliser une variable avant de l'avoir définie** | Python lève immédiatement une `NameError`. | Déclarer et initialiser clairement les variables avant leur première utilisation, dans l'ordre logique du script. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre `x = 10` et `x == 10` en Python ?
2. Après les instructions `a = 5`, `b = a`, `a = 8`, quelle est la valeur de `b` ? Explique pourquoi à l'aide du modèle de références entre noms et objets en mémoire.
3. Parmi les noms de variables suivants, lesquels sont **invalides** en Python et lesquels sont **valides mais déconseillés** selon la PEP 8 : `2nd_epoch`, `learningRate`, `batch_size`, `for`, `list` ?

### Mini-exercice pratique

Modifie [`exercises/variables_memory.py`](exercises/variables_memory.py) (ou crée un petit bloc à la fin) pour :
1. Définir `dataset_size = 2400`, `batch_size = 64` et `num_epochs = 15`.
2. Calculer et afficher le nombre d'étapes complètes par époque (`dataset_size // batch_size`), le nombre d'exemples restants (`dataset_size % batch_size`), et le nombre total d'étapes sur les 15 époques.
3. Vérifier à la main que les résultats affichés sont bien `37` étapes complètes, `32` exemples restants et `555` étapes totales.

---

## 6. À retenir

- Une **variable** associe un nom lisible à un objet stocké en mémoire pour éviter les « nombres magiques » et faciliter la maintenance.
- En Python, une variable est une **référence** vers un objet en mémoire : l'affectation `=` évalue d'abord la droite, puis lie le nom de gauche à l'objet obtenu.
- Python utilise un **typage dynamique** : c'est l'objet en mémoire qui porte le type, pas le nom de la variable.
- Respecter la **PEP 8** : `snake_case` pour les variables, `UPPER_SNAKE_CASE` pour les constantes, et ne jamais écraser les noms intégrés (`list`, `sum`, `str`, `id`, etc.).
- L'affectation multiple (`a, b = b, a`) permet d'échanger deux variables proprement en une seule ligne.

---

## Références

- Documentation officielle Python — *Assignment statements* : https://docs.python.org/3/reference/simple_stmts.html#assignment-statements
- Documentation officielle Python — *Data model (Objects, values and types)* : https://docs.python.org/3/reference/datamodel.html
- PEP 8 — *Style Guide for Python Code (Naming Conventions)* : https://peps.python.org/pep-0008/#naming-conventions
- Allen B. Downey, *Think Python: How to Think Like a Computer Scientist* (3e éd., O'Reilly) — Chapitre 2 (« Variables and Statements »).
