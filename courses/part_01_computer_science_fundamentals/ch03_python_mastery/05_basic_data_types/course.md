# 3.5. Types de données fondamentaux (`int`, `float`, `str`, `bool`, `None`) et conversions de types

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3A : Premiers pas
- **Point du sommaire** : `3.5. Types de données fondamentaux (`int`, `float`, `str`, `bool`, `None`) et conversions de types` (`sources/table_of_contents.md`)

---

## 1. Intuition

En mémoire, un ordinateur ne manipule que des bits (`0` et `1`). Pour savoir s'il doit **additionner** deux valeurs (`10 + 20 = 30`) ou les **coller bout à bout** (`"10" + "20" = "1020"`), Python associe à chaque valeur un **type de données**.

Le type définit deux choses essentielles :
1. **La nature de l'information représentée** (un nombre entier, un décimal, du texte, un état vrai/faux ou une absence de valeur).
2. **Les opérations autorisées** sur cette valeur (on peut diviser deux nombres, mettre une chaîne en minuscules, mais pas diviser un texte par un entier).

En Machine Learning, maîtriser ces types fondamentaux est indispensable dès le premier jour : les fichiers bruts (CSV, JSON, formulaires, logs) arrivent presque toujours sous forme de **texte (`str`)** avec des **valeurs manquantes (`None`)**. Avant d'entraîner le moindre modèle, il faut convertir chaque colonne dans le bon type.

---

## 2. Explication structurée

### Les 5 types scalaires fondamentaux de Python

| Type | Nom Python | Rôle | Exemples | Usage typique en ML |
| :--- | :--- | :--- | :--- | :--- |
| **Entier** | `int` | Nombres entiers positifs, négatifs ou nuls (précision arbitraire en Python) | `0`, `42`, `-7`, `1_000_000` | Nombre d'époques, taille de batch, identifiants, indices |
| **Flottant** | `float` | Nombres réels approchés en virgule flottante (norme IEEE 754, 64 bits) | `3.14`, `-0.001`, `1e-4` | Taux d'apprentissage (*learning rate*), probabilités, métriques (`accuracy`, `loss`) |
| **Chaîne** | `str` | Séquence immuable de caractères Unicode | `"chat"`, `'v1.2'`, `""` | Textes NLP, noms de features, chemins de fichiers |
| **Booléen** | `bool` | Valeur de vérité logique (`True` ou `False`) | `True`, `False` | Drapeaux de configuration (`use_gpu`), masques de filtrage |
| **Absence** | `NoneType` | Valeur unique `None` indiquant l'absence de résultat ou de donnée | `None` | Valeur manquante, paramètre optionnel non renseigné |

> **Astuce de lisibilité** : depuis Python 3.6, on peut utiliser le tiret bas `_` comme séparateur de milliers dans les nombres (`1_000_000` vaut `1000000`) sans changer leur valeur.

### Typage dynamique et typage fort

Python est un langage à **typage dynamique** et **fort** :
- **Dynamique** : le type est attaché à la **valeur** (l'objet en mémoire), pas à la variable. On n'a pas besoin de déclarer `int x = 5;` avant d'utiliser `x = 5`.
- **Fort** : Python refuse les conversions implicites ambiguës entre types incompatibles. Par exemple, `"5" + 2` lève une erreur `TypeError` au lieu de deviner si le résultat attendu est `7` ou `"52"`.

Pour inspecter un type en pratique :
- `type(x)` renvoie le type exact de `x` (utile pour déboguer).
- `isinstance(x, int)` vérifie si `x` est d'un type donné (ou d'un sous-type) : c'est la méthode recommandée dans le code applicatif.

### Trois subtilités incontournables à connaître tôt

1. **Précision des flottants (`float`)** : en binaire (IEEE 754), certains décimaux simples comme `0.1` ou `0.2` n'ont pas de représentation exacte. Ainsi, `0.1 + 0.2` vaut `0.30000000000000004` et `0.1 + 0.2 == 0.3` renvoie `False`. Pour comparer deux flottants, on utilise `math.isclose(a, b)`.
2. **`bool` est un sous-type de `int`** : en Python, `True == 1` et `False == 0`, et `isinstance(True, int)` renvoie `True`. C'est très pratique en data science pour compter des conditions vraies (`sum([True, False, True]) == 2`), mais il faut en être conscient lors des vérifications de types.
3. **Tester `None` avec `is`**, jamais avec `==` : `None` est un objet unique (*singleton*). La convention officielle (PEP 8) impose d'écrire `if x is None:` et `if x is not None:`.

### Conversions explicites de types (*type casting*) et *truthiness*

Pour convertir explicitement une valeur d'un type vers un autre, on appelle le constructeur du type cible :

- `int("42")` → `42` | `int(3.9)` → `3` (**tronque** vers zéro, n'arrondit pas ; pour arrondir, utiliser `round(3.9)` → `4`).
- `float("0.75")` → `0.75` | `float(5)` → `5.0`.
- `str(100)` → `"100"`.
- `bool(x)` évalue la **valeur de vérité (*truthiness*)** de `x` :
  - Sont considérés comme **`False`** (*falsy*) : `False`, `None`, `0`, `0.0`, `""` (chaîne vide) et les conteneurs vides (`[]`, `{}`, `()`).
  - Tout le reste est **`True`** (*truthy*), y compris la chaîne `"False"` ou `"0"` car ce sont des chaînes **non vides** !

---

## 3. Pratique / Code

Le script ci-dessous illustre les 5 types fondamentaux, leurs subtilités (`IEEE 754`, `None`, `bool`), les conversions explicites et une fonction de typage d'un enregistrement brut issu d'un jeu de données.

Le fichier exécutable se trouve dans [`exercises/types_and_casting.py`](exercises/types_and_casting.py).

```python
import math


def parse_ml_record(
    raw_age: str,
    raw_score: str,
    raw_active: str,
    raw_note: str,
) -> dict[str, int | float | bool | str | None]:
    """Convertit des champs textuels bruts (ex. CSV) vers des types Python adaptés."""
    age = int(raw_age.strip())
    score = float(raw_score.strip())
    is_active = raw_active.strip().lower() == "true"
    cleaned_note = raw_note.strip()
    note: str | None = None if cleaned_note in ("", "NA", "null") else cleaned_note

    return {
        "age": age,
        "score": score,
        "is_active": is_active,
        "note": note,
    }
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/05_basic_data_types/exercises/types_and_casting.py"
```

Sortie réelle vérifiée :

```text
=== 1. Les 5 types fondamentaux ===
epochs                 | valeur=50           | type=int
learning_rate          | valeur=0.001        | type=float
model_name             | valeur='random_forest_v1' | type=str
use_gpu                | valeur=False        | type=bool
early_stop_epoch       | valeur=None         | type=NoneType

=== 2. Particularités importantes ===
bool est un sous-type de int : isinstance(True, int) -> True
0.1 + 0.2 == 0.3             -> False (valeur réelle : 0.30000000000000004)
math.isclose(0.1 + 0.2, 0.3) -> True
Test de None avec 'is'       -> True

=== 3. Conversions explicites (casting) ===
int('42')      -> 42
int(3.9)       -> 3 (troncature vers zéro, pas d'arrondi)
float('0.75')  -> 0.75
str(100)       -> '100'
bool('False')  -> True (chaîne non vide = True !)
bool('')       -> False

=== 4. Exemple orienté ML : typage d'une ligne brute ===
age                    | valeur=29           | type=int
score                  | valeur=0.875        | type=float
is_active              | valeur=True         | type=bool
note                   | valeur=None         | type=NoneType
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Utiliser `bool("False")` pour convertir un texte en booléen** | Toute chaîne non vide vaut `True` : `"False"` devient `True` silencieusement, ce qui corrompt la configuration ou les labels. | Comparer explicitement la chaîne normalisée : `raw.strip().lower() == "true"` (ou lever une erreur sur une valeur inattendue). |
| **Comparer des `float` avec `==`** | À cause de l'encodage binaire IEEE 754 (`0.1 + 0.2 != 0.3`), les tests d'égalité stricte échouent de façon imprévisible. | Utiliser `math.isclose(a, b, rel_tol=1e-9)` pour les comparaisons numériques, et le module `decimal.Decimal` pour les montants financiers exacts. |
| **Appeler `int("3.14")` directement** | `int()` n'accepte pas de point décimal dans une chaîne et lève `ValueError`. | Convertir d'abord avec `float("3.14")` puis appliquer `int()` ou `round()` selon la règle métier voulue. |
| **Écrire `if x == None:`** | Moins idiomatique et potentiellement faussé par des objets qui redéfinissent l'opérateur `==`. | Toujours écrire `if x is None:` ou `if x is not None:` (recommandation PEP 8). |
| **Confondre `None`, `0` et `""` dans un `if x:`** | `if score:` évalue à `False` si `score == 0.0`, alors qu'un score nul est une mesure valide et non une donnée manquante. | Tester explicitement l'absence avec `if score is not None:` lorsque `0` ou `0.0` est une valeur légitime. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre `int(3.9)` et `round(3.9)` ? Que renvoie `int(-3.9)` ?
2. Pourquoi `bool("0")` renvoie-t-il `True` alors que `bool(0)` renvoie `False` ?
3. Dans un pipeline ML qui lit une métrique `loss` pouvant valoir `0.0` ou `None` (si le calcul a été ignoré), pourquoi `if loss:` est-il un bug ? Comment l'écrire proprement ?

### Mini-exercice pratique

Modifie [`exercises/types_and_casting.py`](exercises/types_and_casting.py) pour enrichir `parse_ml_record` :
1. Ajoute un paramètre `raw_epochs: str` qui doit accepter des chaînes comme `"10"` ou `"10.0"` et les convertir proprement en `int`.
2. Gère aussi les valeurs `"yes"` / `"1"` comme `True` et `"no"` / `"0"` comme `False` dans `raw_active`, en levant une `ValueError` explicite si la chaîne ne correspond à aucune valeur reconnue.
3. Exécute le script et vérifie les types affichés avec `inspect_value`.

---

## 6. À retenir

- Les 5 types scalaires de base en Python sont **`int`**, **`float`**, **`str`**, **`bool`** et **`None`** (`NoneType`).
- Python est à **typage dynamique** (le type appartient à l'objet) et **fort** (pas de conversions implicites dangereuses comme `"5" + 2`).
- Les flottants (`float`) suivent la norme IEEE 754 : ne jamais tester leur égalité stricte avec `==`, utiliser **`math.isclose()`**.
- Les conversions explicites (`int()`, `float()`, `str()`, `bool()`) doivent être manipulées avec prudence : `int(3.9)` tronque, `bool("False")` vaut `True`.
- Tester la présence ou l'absence d'une valeur avec **`is None` / `is not None`**, jamais avec `== None` ni un simple `if x:` si `0` est valide.

---

## Références

- Documentation officielle Python 3 — *Built-in Types* : https://docs.python.org/3/library/stdtypes.html
- Documentation officielle Python 3 — *Floating-Point Arithmetic: Issues and Limitations* : https://docs.python.org/3/tutorial/floatingpoint.html
- PEP 8 — *Style Guide for Python Code* (section *Programming Recommendations*, comparaison à `None`) : https://peps.python.org/pep-0008/
