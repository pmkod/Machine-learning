# 3.16. Les tuples et le déballage (*unpacking*)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3C : Structures de données
- **Point du sommaire** : `3.16. Les tuples et le déballage (*unpacking*)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Parfois, vous avez une collection ordonnée de valeurs qui forme un **enregistrement fixe** qui ne doit pas changer : des coordonnées géographiques `(latitude, longitude)`, les dimensions d'une image `(hauteur, largeur, canaux)`, ou le triplet de métriques `(precision, recall, f1)` retourné par une fonction d'évaluation.

Le **tuple** (`tuple`) est une séquence ordonnée **immuable** : une fois créé, on ne peut ni ajouter, ni retirer, ni remplacer ses éléments. Il joue un double rôle en Python : protéger les données contre toute modification accidentelle et exprimer clairement l'intention (« ceci est un paquet fixe de valeurs »).

Le **déballage (*unpacking*)** est le mécanisme élégant qui permet d'extraire directement les éléments d'un tuple (ou de n'importe quel itérable) dans des variables nommées en une seule ligne lisible : `precision, recall, f1 = evaluate(y_true, y_pred)`.

---

## 2. Explication structurée

### Création et syntaxe d'un tuple

En Python, c'est **la virgule** qui crée le tuple, pas uniquement les parenthèses (même si les parenthèses améliorent la lisibilité et sont obligatoires dans certains contextes).

```python
point = (48.8566, 2.3522)   # Tuple classique
dimensions = 224, 224, 3    # Parenthèses implicites (packing)
vide = ()                   # Tuple vide (ou tuple())
singleton = (42,)           # Virgule OBLIGATOIRE pour 1 seul élément !
pas_un_tuple = (42)         # Ceci est un int, pas un tuple
```

### Propriétés clés des tuples

- **Ordonnés et indexables** : supportent `t[0]`, `t[-1]`, `t[1:3]`, `len(t)`, `x in t`.
- **Immuables** : `t[0] = 99` lève une erreur `TypeError: 'tuple' object does not support item assignment`.
- **Hachables** (*hashable*) si tous leurs éléments sont immuables : un tuple peut donc servir de **clé de dictionnaire** ou d'élément d'un **`set`**, contrairement à une `list`. Exemple : `cache[(batch_size, lr)] = score`.
- **Légers en mémoire** : légèrement plus compacts et rapides à créer qu'une liste équivalente.

### Le déballage (*unpacking*) sous toutes ses formes

| Technique | Syntaxe | Cas d'usage courant |
| :--- | :--- | :--- |
| **Unpacking classique** | `h, w, c = (224, 224, 3)` | Récupérer plusieurs valeurs retournées par une fonction |
| **Échange de variables** | `a, b = b, a` | Permuter deux valeurs sans variable temporaire |
| **Ignorer des valeurs** | `model, _, score = ("rf", 120, 0.88)` | Convention `_` pour une valeur volontairement ignorée |
| **Unpacking étendu (`*`)** | `first, *rest, last = scores` | Capturer un nombre variable d'éléments dans une `list` |
| **Unpacking dans `for`** | `for name, score in results:` | Parcourir proprement une liste de paires, `enumerate()` ou `zip()` |

### Nuance importante : immuabilité du tuple vs contenu mutable

Un tuple garantit que ses **références** ne changent pas, mais si l'un de ses éléments est un objet mutable (par exemple une liste `t = ([1, 2], 3)`), la liste interne reste modifiable (`t[0].append(99)` fonctionne) et le tuple n'est plus hachable. En pratique, évitez de placer des objets mutables dans un tuple destiné à être immuable ou utilisé comme clé.

---

## 3. Pratique / Code

Le script exécutable se trouve dans [`exercises/tuples_unpacking.py`](exercises/tuples_unpacking.py).

```python
"""Démonstration des tuples et du déballage (unpacking) en Python."""


def summarize_metrics(scores: list[float]) -> tuple[float, float, float]:
    """Retourne (minimum, maximum, moyenne) sous forme de tuple."""
    return min(scores), max(scores), sum(scores) / len(scores)


def main() -> None:
    # 1. Création et tuple à un seul élément (la virgule est indispensable)
    single_value = (42,)
    not_a_tuple = (42)
    print(f"type((42,)) = {type(single_value).__name__}")
    print(f"type((42))  = {type(not_a_tuple).__name__}")

    # 2. Retour multiple de fonction et unpacking classique
    accuracies = [0.72, 0.81, 0.85, 0.79, 0.88]
    low, high, avg = summarize_metrics(accuracies)
    print(f"Min : {low:.2f} | Max : {high:.2f} | Moyenne : {avg:.2f}")

    # 3. Unpacking étendu avec * (capture un nombre variable d'éléments)
    first_epoch, *middle_epochs, last_epoch = accuracies
    print(f"Première : {first_epoch} | Intermédiaires : {middle_epochs} | Dernière : {last_epoch}")

    # 4. Échange de variables sans variable temporaire
    train_ratio, test_ratio = 0.2, 0.8
    train_ratio, test_ratio = test_ratio, train_ratio
    print(f"Après échange -> train_ratio={train_ratio}, test_ratio={test_ratio}")

    # 5. Unpacking dans une boucle for (ex. liste de paires (modèle, score))
    results = [("baseline", 0.71), ("random_forest", 0.86), ("xgboost", 0.89)]
    print("Résultats par modèle :")
    for idx, (model_name, f1_score) in enumerate(results, start=1):
        print(f"  {idx}. {model_name:<15} -> F1 = {f1_score:.2f}")


if __name__ == "__main__":
    main()
```

Commande d'exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/16_tuples_and_unpacking/exercises/tuples_unpacking.py"
```

Sortie vérifiée :

```text
type((42,)) = tuple
type((42))  = int
Min : 0.72 | Max : 0.88 | Moyenne : 0.81
Première : 0.72 | Intermédiaires : [0.81, 0.85, 0.79] | Dernière : 0.88
Après échange -> train_ratio=0.8, test_ratio=0.2
Résultats par modèle :
  1. baseline        -> F1 = 0.71
  2. random_forest   -> F1 = 0.86
  3. xgboost         -> F1 = 0.89
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier la virgule dans un tuple à 1 élément : `(42)`** | Python l'interprète comme des parenthèses de regroupement (`int`), ce qui casse tout code attendant un tuple (ex. `shape=(10,)`). | Toujours écrire `(42,)` pour un tuple d'un seul élément. |
| **Mauvais nombre de variables lors de l'unpacking** | `a, b = (1, 2, 3)` lève `ValueError: too many values to unpack`. | Vérifier l'arité attendue ou utiliser `*rest` quand la longueur est variable. |
| **Retourner un tuple de 6+ valeurs anonymes** | `a, b, c, d, e, f = run()` devient illisible et source d'inversions silencieuses. | Au-delà de 3–4 valeurs, préférer un dictionnaire, un `NamedTuple` ou une `dataclass` (voir point `3.32`). |
| **Mettre une liste dans un tuple utilisé comme clé de `dict`** | Lève `TypeError: unhashable type: 'list'`. | Ne stocker que des éléments immuables (ou convertir la liste interne en `tuple`) pour les clés. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi `(5)` est-il de type `int` alors que `(5,)` est de type `tuple` ?
2. Quel est le type de la variable `middle` après `first, *middle, last = (10, 20, 30, 40)` ?
3. Donne deux raisons concrètes de préférer un `tuple` à une `list` pour représenter la forme (*shape*) d'une image `(224, 224, 3)`.

### Mini-exercice pratique

Complète [`exercises/tuples_unpacking.py`](exercises/tuples_unpacking.py) en ajoutant une fonction `best_model(results: list[tuple[str, float]]) -> tuple[str, float]` qui parcourt une liste de couples `(nom_modele, score)` en utilisant le déballage dans une boucle `for` et retourne le couple ayant le meilleur score.
- Déballe le résultat dans `winner_name, winner_score` et affiche-le.

---

## 6. À retenir

- Un **tuple** est une séquence **ordonnée et immuable**, idéale pour représenter un enregistrement fixe (coordonnées, dimensions, retour multiple).
- La virgule fait le tuple : un singleton s'écrit `(x,)`.
- Un tuple composé uniquement d'éléments immuables est **hachable** et peut servir de clé de dictionnaire ou d'élément de `set`.
- Le **déballage (*unpacking*)** (`a, b = ...`, `first, *rest = ...`, `a, b = b, a`) rend le code plus lisible et évite les accès par indices magiques (`res[0]`, `res[1]`).
- Pour des structures avec beaucoup de champs, préférez des champs nommés (`NamedTuple` ou `dataclass`) plutôt que de longs tuples anonymes.

---

## Références

- Documentation officielle Python — *Tuples and Sequences* : https://docs.python.org/3/tutorial/datastructures.html#tuples-and-sequences
- PEP 3132 — *Extended Iterable Unpacking* (`*rest`) : https://peps.python.org/pep-3132/
- Documentation officielle Python — *Built-in Types: `tuple`* : https://docs.python.org/3/library/stdtypes.html#tuple
