# 3.10. Conditions imbriquées, opérateur ternaire et `match`/`case`

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise)
- **Point du sommaire** : `3.10. Conditions imbriquées, opérateur ternaire et match/case` (`sources/table_of_contents.md`)

---

## 1. Intuition

Dès qu'une logique métier se complique — valider une configuration d'entraînement, choisir une ressource matérielle (CPU ou GPU), ou réagir à différents événements d'un pipeline ML — un simple `if / else` ne suffit plus.

On est alors tenté d'empiler des `if` dans des `if` dans des `if`. Résultat : le code se décale vers la droite en « pyramide de l'enfer » (*arrow anti-pattern*), devient pénible à lire et propice aux bugs.

Python offre trois outils complémentaires pour structurer des décisions plus riches tout en gardant un code lisible :
1. **Les clauses de garde** (*guard clauses*) pour aplatir les conditions imbriquées.
2. **L'expression conditionnelle (opérateur ternaire)** pour choisir en une ligne entre deux valeurs simples.
3. **Le filtrage par motif structurel (`match` / `case`, Python 3.10+)** pour inspecter à la fois la *forme* et le *contenu* de données structurées (tuples, listes, dictionnaires, objets).

---

## 2. Explication structurée

### 1. Conditions imbriquées vs clauses de garde

Une **condition imbriquée** place un `if` à l'intérieur d'un autre `if`. C'est valide, mais au-delà de 2 niveaux, la charge mentale explose.

```python
# Version imbriquée (difficile à suivre dès qu'on ajoute des cas)
def start_training_nested(num_samples: int, has_labels: bool) -> str:
    if num_samples >= 100:
        if has_labels:
            return "PRET"
        else:
            return "BLOQUE : étiquettes manquantes"
    else:
        return "BLOQUE : données insuffisantes"
```

Le réflexe d'ingénieur consiste à inverser les conditions d'échec pour sortir tôt (*early return*). On appelle cela des **clauses de garde** :

```python
# Version aplatie avec clauses de garde (principe du Zen de Python : "Flat is better than nested")
def start_training_flat(num_samples: int, has_labels: bool) -> str:
    if num_samples < 100:
        return "BLOQUE : données insuffisantes"
    if not has_labels:
        return "BLOQUE : étiquettes manquantes"
    return "PRET"
```

### 2. L'opérateur ternaire (expression conditionnelle)

Contrairement au bloc `if` (qui est une *instruction*), l'opérateur ternaire est une **expression** qui produit directement une valeur :

```python
valeur = resultat_si_vrai if condition else resultat_si_faux
```

Exemple typique :
```python
device = "GPU" if gpu_available else "CPU"
```

- **Quand l'utiliser** : pour une affectation simple et courte entre deux valeurs.
- **Quand l'éviter** : dès qu'il y a des effets de bord, des calculs complexes, ou plusieurs ternaires imbriqués (`a if c1 else b if c2 else c`), qui nuisent fortement à la lisibilité.

### 3. Le filtrage par motif structurel (`match` / `case`, Python 3.10+)

Introduit par les **PEP 634, 635 et 636** (Python 3.10), `match` / `case` va bien au-delà d'un simple `switch` en C ou Java : il réalise du **Structural Pattern Matching** (filtrage par motif structurel).

Il permet de :
- comparer des valeurs littérales (`case "f1":`) ;
- combiner plusieurs alternatives avec `|` (`case "f1" | "roc_auc":`) ;
- **déstructurer** des séquences ou des dictionnaires et capturer des variables (`case {"type": "train", "epochs": int(epochs)}:`) ;
- ajouter une condition supplémentaire appelée **garde** (`if epochs > 0`) ;
- définir un cas par défaut universel avec le joker `_` (`case _:`).

| Besoin | Outil recommandé |
| :--- | :--- |
| Vérifier des préconditions avant le cœur d'une fonction | Clauses de garde (`if ...: return`) |
| Choisir entre 2 valeurs courtes dans une affectation | Opérateur ternaire (`a if cond else b`) |
| Comparer des plages numériques (`score >= 0.85`) | `if / elif / else` |
| Router des messages/événements selon leur structure (dict, tuple, classe) | `match / case` |

> **Remarque importante** : contrairement au `switch` de C/Java, il n'y a **pas de *fall-through*** en Python : seul le premier `case` qui correspond est exécuté, sans avoir besoin d'écrire `break`.

---

## 3. Pratique / Code

Le script [`exercises/pipeline_event_dispatcher.py`](exercises/pipeline_event_dispatcher.py) combine clauses de garde, opérateur ternaire et `match`/`case` pour piloter un mini-orchestrateur de pipeline ML.

```python
"""Clauses de garde, opérateur ternaire et match/case (Python 3.10+)."""


def evaluate_training_eligibility(
    num_samples: int,
    has_labels: bool,
    gpu_available: bool,
) -> str:
    """Vérifie si un entraînement peut démarrer avec des clauses de garde (sans imbrication)."""
    if num_samples < 100:
        return "BLOQUE : jeu de données insuffisant (< 100 lignes)."
    if not has_labels:
        return "BLOQUE : étiquettes manquantes pour l'apprentissage supervisé."

    # Opérateur ternaire : concis pour choisir entre deux valeurs simples
    device = "GPU" if gpu_available else "CPU"
    return f"PRET : entraînement lancé sur {device} ({num_samples} exemples)."


def handle_pipeline_event(event: dict[str, object]) -> str:
    """Route un événement structuré du pipeline ML avec match/case."""
    match event:
        case {"type": "train", "epochs": int(epochs)} if epochs > 0:
            return f"Lancement de l'entraînement pour {epochs} époques."
        case {"type": "train", "epochs": epochs}:
            return f"Configuration invalide : epochs={epochs!r} doit être un entier > 0."
        case {"type": "evaluate", "metric": "f1" | "roc_auc" as metric}:
            return f"Évaluation lancée avec la métrique prioritaire '{metric}'."
        case {"type": "deploy", "env": env, "threshold": float(th)} if 0.0 <= th <= 1.0:
            return f"Déploiement vers '{env}' avec seuil de décision {th:.2f}."
        case _:
            return f"Événement non reconnu ou incomplet : {event}"
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/10_nested_ternary_match/exercises/pipeline_event_dispatcher.py"
```

Sortie réelle vérifiée :

```text
=== Clauses de garde & opérateur ternaire ===
BLOQUE : jeu de données insuffisant (< 100 lignes).
BLOQUE : étiquettes manquantes pour l'apprentissage supervisé.
PRET : entraînement lancé sur CPU (1200 exemples).
PRET : entraînement lancé sur GPU (1200 exemples).

=== Filtrage par motif (match / case) ===
{'type': 'train', 'epochs': 10} -> Lancement de l'entraînement pour 10 époques.
{'type': 'train', 'epochs': -3} -> Configuration invalide : epochs=-3 doit être un entier > 0.
{'type': 'evaluate', 'metric': 'roc_auc'} -> Évaluation lancée avec la métrique prioritaire 'roc_auc'.
{'type': 'deploy', 'env': 'staging', 'threshold': 0.75} -> Déploiement vers 'staging' avec seuil de décision 0.75.
{'type': 'unknown'} -> Événement non reconnu ou incomplet : {'type': 'unknown'}
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Imbriquer 3+ niveaux de `if`** | Difficile à tester, à relire et à maintenir ; cache le chemin nominal. | Aplatir avec des **clauses de garde** (`if ...: return`) ou extraire une fonction dédiée. |
| **Chaîner des opérateurs ternaires** | `a if c1 else b if c2 else c` force le lecteur à décoder la précédence mentale. | Réserver le ternaire à un choix binaire simple ; utiliser `if / elif / else` dès qu'il y a 3 cas ou plus. |
| **Utiliser un nom de variable nu dans `case`** | `case MY_CONST:` ne compare PAS à la valeur de `MY_CONST` : il **capture** n'importe quelle valeur et écrase la variable ! | Utiliser un attribut qualifié (`case Status.OK:` via `Enum`) ou un littéral pour comparer des constantes. |
| **Oublier la version minimale de Python** | `match` / `case` déclenche une `SyntaxError` sur Python 3.9 et antérieur. | Vérifier la version cible du projet (`pyproject.toml` : `requires-python >= "3.10"`). |
| **Oublier que `int` correspond aussi à `bool`** | En Python, `bool` hérite de `int` (`isinstance(True, int)` est `True`), donc `int(epochs)` capture `True` (`1`). | Si les booléens doivent être exclus, ajouter une garde `not isinstance(epochs, bool)` ou valider le schéma en amont. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi le motif `case {"type": "train", "epochs": -3}` passe-t-il dans le deuxième `case` de `handle_pipeline_event` plutôt que dans le premier ?
2. Si vous écrivez `EXPECTED = "train"` puis `case EXPECTED:`, que va faire Python lors de l'exécution du `match` ?
3. Dans quel cas vaut-il mieux utiliser un dictionnaire de correspondance (*dispatch table*) ou `if / elif` plutôt que `match / case` ?

### Mini-exercice pratique

Ajoute un nouveau `case` dans [`exercises/pipeline_event_dispatcher.py`](exercises/pipeline_event_dispatcher.py) pour gérer l'événement :
- `{"type": "rollback", "version": int(v)}` lorsque `v >= 1`, qui renvoie `f"Rollback déclenché vers la version v{v}."`.
- Ajoute deux cas de test dans le bloc `if __name__ == "__main__":` : un valide (`version: 2`) et un invalide (`version: 0`), puis exécute le script pour vérifier le résultat.

---

## 6. À retenir

- Préférez les **clauses de garde** aux conditions profondément imbriquées (*« Flat is better than nested »*).
- Utilisez l'**opérateur ternaire** (`a if cond else b`) uniquement pour un choix binaire court et sans effet de bord.
- `match` / `case` (Python 3.10+) effectue du **filtrage par motif structurel** : il déstructure des dictionnaires, tuples ou objets et accepte des gardes `if`.
- Un nom simple dans un `case` agit comme une **variable de capture**, jamais comme une constante de comparaison (utilisez un `Enum` ou un nom pointé pour comparer).
- Le joker `case _:` sert de branche par défaut et doit toujours être placé en dernier.

---

## Références

- Documentation officielle Python — *`match` Statements* : https://docs.python.org/3/tutorial/controlflow.html#match-statements
- PEP 636 — *Structural Pattern Matching: Tutorial* : https://peps.python.org/pep-0636/
- PEP 20 — *The Zen of Python* : https://peps.python.org/pep-0020/
