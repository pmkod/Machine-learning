# 3.22. Portée des variables (règle LEGB) et fonctions anonymes (`lambda`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3D : Fonctions et organisation
- **Point du sommaire** : `3.22. Portée des variables (règle LEGB) et fonctions anonymes (`lambda`)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imagine deux fonctions différentes dans ton projet ML : l'une calcule la moyenne des âges, l'autre calcule la moyenne des scores F1. Toutes les deux utilisent une variable appelée `total`. Heureusement, elles ne s'écrasent pas mutuellement : chaque fonction dispose de son propre **espace de travail isolé**, appelé sa **portée** (*scope*). Sans cette isolation, un programme de plus de 50 lignes deviendrait impossible à maintenir.

Mais que se passe-t-il quand une fonction lit une constante définie en haut du fichier, ou quand une fonction est définie à l'intérieur d'une autre ? Python suit une règle de recherche unique, simple et déterministe : la **règle LEGB**.

Dans le même esprit de concision, il arrive souvent qu'on ait besoin d'une minuscule fonction à usage unique — par exemple pour dire à `sorted()` sur quel champ trier une liste d'expériences. Plutôt que d'encombrer le fichier avec un `def` complet, Python propose les **fonctions anonymes (`lambda`)**.

---

## 2. Explication structurée

### La règle LEGB : comment Python résout un nom de variable

Quand Python rencontre un nom (par exemple `threshold` ou `len`), il cherche sa définition dans **quatre portées imbriquées**, strictement dans cet ordre, et s'arrête à la première correspondance :

```text
+-------------------------------------------------------+
| B — Built-in (len, sum, max, ValueError, ...)         |
|  +-------------------------------------------------+  |
|  | G — Global (niveau du module / fichier .py)     |  |
|  |  +-------------------------------------------+  |  |
|  |  | E — Enclosing (fonction englobante)       |  |  |
|  |  |  +-------------------------------------+  |  |  |
|  |  |  | L — Local (fonction en cours)       |  |  |  |
|  |  |  +-------------------------------------+  |  |  |
|  |  +-------------------------------------------+  |  |
|  +-------------------------------------------------+  |
+-------------------------------------------------------+
Ordre de recherche : L -> E -> G -> B (puis NameError si introuvable)
```

| Niveau | Nom | Ce qu'il contient | Durée de vie |
| :--- | :--- | :--- | :--- |
| **L** | **Local** | Paramètres et variables assignées dans la fonction courante. | Le temps de l'appel de la fonction. |
| **E** | **Enclosing** | Variables des fonctions englobantes (cas des fonctions imbriquées / *closures*). | Conservées tant que la fonction interne existe. |
| **G** | **Global** | Variables, fonctions et imports définis au niveau racine du fichier (module). | Toute la durée de vie du module. |
| **B** | **Built-in** | Noms prédéfinis par Python (`len`, `range`, `print`, `int`, etc.). | Toute la durée de l'interpréteur. |

### Lecture vs Réassignation (`global` et `nonlocal`)

- **En lecture**, une fonction peut lire librement une variable `E`, `G` ou `B`.
- **En écriture (assignation `x = ...`)**, Python considère **par défaut** que `x` est une variable **locale**. Si tu tentes de faire `count += 1` sur une variable globale ou englobante sans la déclarer explicitement, Python lève `UnboundLocalError`.
- Pour réassigner explicitement :
  - `nonlocal x` cible la portée englobante (**E**) — utile dans les fermetures (*closures*) et décorateurs.
  - `global x` cible la portée globale (**G**) — **à éviter autant que possible** en ingénierie, car l'état global caché rend le code imprévisible et difficile à tester. Préfère passer des arguments et retourner des valeurs.

### Fermetures (*closures*)

Lorsqu'une fonction interne utilise une variable de sa fonction englobante (portée **E**) et est retournée à l'appelant, elle « capture » cette variable en mémoire : c'est une **fermeture** (*closure*). C'est très pratique pour fabriquer des fonctions paramétrées (par exemple un classifieur configuré avec un seuil donné).

### Fonctions anonymes (`lambda`)

Une expression `lambda` crée une fonction anonyme sur une seule expression :

```python
lambda parametre_1, parametre_2: expression_retournee
```

Caractéristiques essentielles :
- **Une seule expression** (pas d'instructions multi-lignes comme `for`, `try`, ou affectations classiques).
- **Retour implicite** : la valeur de l'expression est automatiquement retournée (on n'écrit pas `return`).
- **Usage idiomatique** : passer une petite fonction en argument ponctuel, notamment le paramètre `key=` de `sorted()`, `min()` ou `max()`.

---

## 3. Pratique / Code

Le script [`exercises/scope_and_lambda_demo.py`](exercises/scope_and_lambda_demo.py) démontre ensemble la règle LEGB (avec une constante globale, une fermeture `nonlocal` et une variable locale) et un tri multi-critères d'expériences ML avec `lambda`.

```python
# Portée globale (Global)
DEFAULT_THRESHOLD = 0.5


def make_threshold_classifier(threshold: float = DEFAULT_THRESHOLD):
    """Retourne une fonction de classification configurée par fermeture (Enclosing)."""
    call_count = 0  # Variable dans la portée englobante (Enclosing)

    def classify(probability: float) -> int:
        nonlocal call_count  # Permet de réassigner call_count dans la portée englobante
        call_count += 1
        label = 1 if probability >= threshold else 0  # Portée locale (Local)
        return label

    def get_call_count() -> int:
        return call_count

    return classify, get_call_count
```

Et pour trier des expériences par score F1 décroissant puis latence croissante :

```python
ranked = sorted(
    experiments,
    key=lambda exp: (-exp["f1"], exp["latency_ms"]),
)
```

Pour exécuter le script depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/22_scope_and_lambda/exercises/scope_and_lambda_demo.py"
```

Sortie réelle vérifiée :

```text
Probabilités : [0.25, 0.72, 0.68, 0.91]
Prédictions (seuil 0.7) : [0, 1, 0, 1]
Nombre d'appels enregistrés : 4

Classement des modèles (meilleur F1, puis latence la plus faible) :
  1. gbdt_v1 -> F1=0.89, latence=9.1 ms
  2. rf_v2 -> F1=0.89, latence=18.5 ms
  3. logreg_v1 -> F1=0.81, latence=2.4 ms
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Masquer (*shadow*) un built-in (`list = [1, 2]`, `sum = 0`)** | Le nom local ou global masque la fonction intégrée Python ; `list(...)` ou `sum(...)` lève ensuite `TypeError`. | Ne jamais nommer une variable `list`, `dict`, `set`, `id`, `sum`, `min`, `max`, `type`. |
| **Utiliser `global` pour partager des données entre fonctions** | Crée un couplage invisible : l'ordre d'appel des fonctions change les résultats, ce qui ruine la reproductibilité. | Passer explicitement les données en paramètres et retourner les résultats (ou utiliser une classe si un état persistant est légitime). |
| **Assigner une `lambda` à une variable (`f = lambda x: ...`)** | Contredit explicitement PEP 8 : moins lisible et tracebacks moins clairs (`<lambda>` au lieu du nom de fonction). | Utiliser `def` dès que la fonction mérite un nom ou dépasse une expression triviale. |
| **Capturer une variable de boucle dans une `lambda` (`[lambda: i for i in range(3)]`)** | Liaison tardive (*late binding*) : toutes les lambdas liront la **dernière** valeur de `i` (`2`), pas celle de l'itération. | Capturer la valeur par argument par défaut (`lambda i=i: i`) ou écrire une petite fonction fabrique. |

---

## 5. Vérification

### Questions de compréhension

1. Dans quel ordre Python résout-il les portées selon la règle LEGB ? Que se passe-t-il s'il ne trouve le nom dans aucune des quatre ?
2. Pourquoi le code suivant lève-t-il `UnboundLocalError` ?
   ```python
   x = 10
   def increment():
       x = x + 1
   ```
3. Quand une `lambda` est-elle un bon choix, et quand faut-il impérativement la remplacer par un `def` ?

### Mini-exercice pratique

En t'appuyant sur [`exercises/scope_and_lambda_demo.py`](exercises/scope_and_lambda_demo.py) :
1. Utilise `min()` avec une `lambda` pour trouver l'expérience ayant la **latence la plus faible** parmi `experiments`.
2. Utilise `sorted()` avec une `lambda` pour trier `experiments` par ratio `f1 / latency_ms` décroissant (efficacité prédictive par milliseconde).
3. Crée une fabrique `make_normalizer(mean: float, std: float)` qui retourne une fermeture `normalize(x: float) -> float` calculant `(x - mean) / std` (et lève `ValueError` si `std <= 0`).

---

## 6. À retenir

- Python résout chaque nom de variable selon la règle **LEGB** : **L**ocal → **E**nclosing → **G**lobal → **B**uilt-in.
- Une assignation dans une fonction crée par défaut une variable **locale** ; modifier une variable englobante ou globale exige `nonlocal` ou `global` (en évitant `global` autant que possible).
- Une **fermeture (*closure*)** permet à une fonction interne de mémoriser l'état de sa fonction englobante.
- Les fonctions **`lambda`** sont des fonctions anonymes d'une seule expression, idéales pour des callbacks ponctuels (`sorted(..., key=lambda ...)`).
- Dès qu'une fonction est réutilisée, nommée ou complexe, préfère toujours `def` (recommandation explicite de PEP 8).

---

## Références

- Documentation officielle Python 3 — *Portées et espaces de noms en Python* : https://docs.python.org/fr/3/tutorial/classes.html#python-scopes-and-namespaces
- Documentation officielle Python 3 — *Expressions lambda* : https://docs.python.org/fr/3/tutorial/controlflow.html#lambda-expressions
- PEP 8 — *Programming Recommendations* (usage de `def` vs `lambda`) : https://peps.python.org/pep-0008/#programming-recommendations
