# 3.9. Indentation, blocs de code et structures conditionnelles (`if`, `elif`, `else`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise)
- **Point du sommaire** : `3.9. Indentation, blocs de code et structures conditionnelles (if, elif, else)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Jusqu'ici, nos programmes s'exécutaient de haut en bas, ligne après ligne, sans jamais dévier. Or, un programme utile — et encore plus un pipeline de Machine Learning — doit **prendre des décisions** selon les données reçues : *si un fichier est corrompu, l'ignorer ; si le score de confiance d'un modèle est élevé, valider automatiquement ; sinon, envoyer le cas à un humain*.

Les structures conditionnelles (`if`, `elif`, `else`) assurent le branchement conditionnel d'un programme : elles dirigent le flux d'exécution vers un **bloc de code** précis selon qu'une condition est évaluée à `True` ou `False`.

Particularité majeure de Python : là où des langages comme C, Java ou JavaScript utilisent des accolades `{ ... }` pour délimiter les blocs, **Python utilise l'indentation (les espaces en début de ligne)**. La mise en page n'est donc pas qu'esthétique : elle fait partie intégrante de la syntaxe du langage.

---

## 2. Explication structurée

### Indentation et blocs de code

Un **bloc de code** (ou *suite*) regroupe les instructions qui dépendent d'une même en-tête (terminée par deux-points `:`).

- **Convention officielle (PEP 8)** : utiliser **4 espaces** par niveau d'indentation.
- **Interdiction de mélanger** tabulations et espaces dans un même fichier (Python 3 lève une `TabError`).
- Une indentation incohérente déclenche immédiatement une `IndentationError` avant même l'exécution du programme.

```text
if condition:          <-- en-tête terminée par ':'
    instruction_1      <-- bloc indenté de 4 espaces (exécuté si condition est vraie)
    instruction_2      <-- toujours dans le même bloc
instruction_suivante   <-- retour à l'alignement initial : hors du bloc `if`
```

### Anatomie de `if`, `elif`, `else`

```python
if condition_1:
    # Exécuté si condition_1 est évaluée comme vraie
    ...
elif condition_2:
    # Testé UNIQUEMENT si condition_1 était fausse
    ...
else:
    # Exécuté uniquement si TOUTES les conditions précédentes étaient fausses
    ...
```

Principes d'exécution essentiels :
1. **Mutuellement exclusif** : dans une chaîne `if / elif / else`, **au plus une branche** est exécutée. Dès qu'une condition est vraie, Python exécute son bloc et **saute** toutes les branches suivantes (`elif` et `else`).
2. **L'ordre compte** : tester d'abord les cas les plus restrictifs ou les validations d'erreurs. Par exemple, si vous testez `score >= 0.5` avant `score >= 0.85`, la seconde branche ne sera jamais atteinte !
3. **Nombre de branches** : `if` est obligatoire (1 seule fois), `elif` est optionnel (0, 1 ou plusieurs fois), `else` est optionnel (0 ou 1 fois, toujours en dernier).

### Valeurs de vérité (*Truthiness*) et opérateurs courants

Une condition n'a pas besoin d'être un booléen strict (`True` / `False`) : Python convertit implicitement l'expression via `bool(expr)`.

| Évalué comme `False` (*falsy*) | Évalué comme `True` (*truthy*) |
| :--- | :--- |
| `False`, `None` | `True` |
| `0`, `0.0`, `0j` | Tout nombre non nul (`-1`, `0.001`, `42`) |
| Séquences/collections vides : `""`, `[]`, `()`, `{}`, `set()` | Toute collection non vide (`"0"`, `[0]`, `{"a": 1}`) |

En Python idiomatique, on écrit `if not dataset:` plutôt que `if len(dataset) == 0:`, et `if model is None:` plutôt que `if model == None:` (car `is` teste l'identité avec le singleton `None`).

Python supporte aussi le **chaînage de comparaisons** mathématique, très lisible pour les seuils en ML :
```python
if 0.0 <= score <= 1.0:
    ...
```

### `if / elif` vs plusieurs `if` indépendants

- **`if / elif / else`** : les cas s'excluent mutuellement (ex. classer une prédiction en `AUTO_ACCEPTE`, `REVUE_HUMAINE` ou `AUTO_REJETE`).
- **Plusieurs `if` successifs** : chaque condition est évaluée indépendamment et plusieurs actions peuvent se cumuler (ex. vérifier plusieurs drapeaux d'alerte sur un jeu de données : valeurs manquantes *et* déséquilibre de classes).

---

## 3. Pratique / Code

Voici un routeur de décisions typique en production ML : selon la validité de la donnée et le score de confiance renvoyé par un classifieur, le système choisit entre acceptation automatique, revue humaine ou rejet.

Le script exécutable se trouve dans [`exercises/model_threshold_router.py`](exercises/model_threshold_router.py).

```python
"""Routage de décisions d'un classifieur à l'aide de if / elif / else."""


def classify_prediction(score: float, is_valid: bool = True) -> str:
    """Attribue une décision métier à partir d'un score de confiance [0.0, 1.0]."""
    if not is_valid:
        return "REJETE_DONNEE_INVALIDE"
    elif score < 0.0 or score > 1.0:
        return "ERREUR_SCORE_HORS_BORNES"
    elif score >= 0.85:
        return "AUTO_ACCEPTE"
    elif score >= 0.50:
        return "REVUE_HUMAINE"
    else:
        return "AUTO_REJETE"


if __name__ == "__main__":
    samples = [
        (0.92, True),
        (0.67, True),
        (0.21, True),
        (1.15, True),
        (0.95, False),
    ]

    for score, is_valid in samples:
        decision = classify_prediction(score, is_valid)
        print(f"score={score:4.2f}, valide={str(is_valid):5s} -> {decision}")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/09_conditionals/exercises/model_threshold_router.py"
```

Sortie réelle vérifiée :

```text
score=0.92, valide=True  -> AUTO_ACCEPTE
score=0.67, valide=True  -> REVUE_HUMAINE
score=0.21, valide=True  -> AUTO_REJETE
score=1.15, valide=True  -> ERREUR_SCORE_HORS_BORNES
score=0.95, valide=False -> REJETE_DONNEE_INVALIDE
```

**Points clés à observer :**
- Le cas `(0.95, False)` est intercepté dès le premier `if not is_valid` : un score élevé ne masque jamais une donnée invalide.
- Le cas `(1.15, True)` est bloqué avant `score >= 0.85` grâce à la vérification des bornes `[0.0, 1.0]`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Mauvais ordre dans les `elif`** | Tester `score >= 0.50` avant `score >= 0.85` rend la seconde branche morte (*unreachable code*). | Ordonner les seuils du plus strict au plus large et traiter d'abord les cas d'erreur. |
| **Utiliser `==` au lieu de `is` pour `None`** | Certains objets personnalisés (ou tableaux NumPy) surchargent `__eq__`, provoquant des comportements inattendus. | Toujours écrire `if x is None:` ou `if x is not None:` (recommandation PEP 8). |
| **Confondre `=` (affectation) et `==` (égalité)** | Écrire `if x = 5:` provoque une `SyntaxError` immédiate. | Utiliser `==` pour comparer des valeurs ; réserver `=` à l'affectation. |
| **Oublier l'effet d'un bloc vide** | Laisser un `if` sans instruction provoque une `IndentationError`. | Utiliser l'instruction neutre `pass` (ou `...`) temporairement si un bloc est encore à implémenter. |
| **Écrire `if flag == True:`** | Verbeux et fragile si `flag` est une valeur *truthy* non booléenne. | Écrire directement `if flag:` (ou `if flag is True:` si le type booléen exact est exigé). |

---

## 5. Vérification

### Questions de compréhension

1. Dans `classify_prediction`, que se passerait-il pour `score=1.15, is_valid=True` si l'on plaçait `elif score >= 0.85:` avant `elif score < 0.0 or score > 1.0:` ?
2. Quelle est la différence d'exécution entre écrire trois `if` consécutifs et écrire un `if` suivi de deux `elif` ?
3. Pourquoi `if []:` est-il évalué comme faux alors que `if [0]:` est évalué comme vrai ?

### Mini-exercice pratique

Modifie [`exercises/model_threshold_router.py`](exercises/model_threshold_router.py) pour ajouter une nouvelle règle métier :
- Si `score` est compris entre `0.45` et `0.50` (inclus), retourner `"ZONE_INCERTAINE_LOG"` afin de tracer les cas proches de la frontière de décision.
- Ajoute deux cas de test (`0.47` et `0.50`) dans `samples` et vérifie que les autres décisions ne régressent pas.

---

## 6. À retenir

- En Python, **l'indentation (4 espaces selon PEP 8)** définit la structure des blocs de code ; chaque bloc suit une en-tête terminée par `:`.
- Une chaîne `if / elif / else` n'exécute **qu'une seule branche**, la première dont la condition est vraie.
- L'ordre des conditions est critique : placez toujours les contrôles d'erreur et les seuils les plus restrictifs en premier.
- Exploitez la *truthiness* (`if not items:`), l'opérateur d'identité pour `None` (`is None`) et les comparaisons chaînées (`0.0 <= x <= 1.0`) pour un code clair et idiomatique.

---

## Références

- Documentation officielle Python — *More Control Flow Tools (`if` Statements)* : https://docs.python.org/3/tutorial/controlflow.html#if-statements
- PEP 8 — *Style Guide for Python Code* (Indentation & Programming Recommendations) : https://peps.python.org/pep-0008/
