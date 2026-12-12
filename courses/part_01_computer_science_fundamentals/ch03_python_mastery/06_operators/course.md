# 3.6. Opérateurs arithmétiques, de comparaison et logiques (`and`, `or`, `not`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3A : Premiers pas
- **Point du sommaire** : `3.6. Opérateurs arithmétiques, de comparaison et logiques (`and`, `or`, `not`)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Manipuler des données ne consiste pas seulement à les stocker : il faut les **transformer** (calculer une moyenne, découper un jeu de données en lots), les **comparer** (vérifier si une probabilité dépasse un seuil) et **combiner plusieurs critères** (accepter une prédiction uniquement si sa confiance est élevée **et** sa latence faible **et** l'utilisateur non bloqué).

Les **opérateurs** sont les symboles et mots-clés qui expriment ces calculs et ces règles de décision. En Python, ils ont été conçus pour se lire presque comme de l'anglais (`and`, `or`, `not`, comparaisons chaînées `0.0 <= score <= 1.0`), mais leur **ordre de priorité** et leur **évaluation paresseuse** doivent être maîtrisés pour éviter des bugs subtils.

---

## 2. Explication structurée

### 1. Opérateurs arithmétiques

| Opérateur | Nom | Exemple | Résultat | Remarque clé |
| :--- | :--- | :--- | :--- | :--- |
| `+` | Addition | `7 + 2` | `9` | Concatène aussi les `str` (`"a" + "b"`) |
| `-` | Soustraction | `7 - 2` | `5` | |
| `*` | Multiplication | `7 * 2` | `14` | Répète aussi une `str` (`"-" * 3` → `"---"`) |
| `/` | Division flottante | `7 / 2` | `3.5` | Renvoie **toujours** un `float` (`8 / 2` → `4.0`) |
| `//` | Division entière (*floor*) | `7 // 2` | `3` | Arrondit vers $-\infty$ (`-7 // 2` → `-4`) |
| `%` | Modulo (reste) | `7 % 2` | `1` | Très utile pour tester la parité (`n % 2 == 0`) ou des pas périodiques (`step % 100 == 0`) |
| `**` | Puissance | `2 ** 8` | `256` | Associatif à droite : `2 ** 3 ** 2` vaut `2 ** 9 = 512` |

Les **opérateurs d'affectation augmentée** (`+=`, `-=`, `*=`, `/=`, `//=`, `%=`, `**=`) combinent opération et réaffectation : `total += score` équivaut à `total = total + score` pour les types immuables.

### 2. Opérateurs de comparaison

Ils comparent deux valeurs et renvoient un booléen (`True` ou `False`) :

| Opérateur | Signification | Exemple |
| :--- | :--- | :--- |
| `==` | Égalité de valeur | `epochs == 50` |
| `!=` | Différence de valeur | `status != "failed"` |
| `<` / `<=` | Inférieur / Inférieur ou égal | `loss < 0.05` |
| `>` / `>=` | Supérieur / Supérieur ou égal | `accuracy >= 0.85` |

**Force propre à Python : les comparaisons chaînées.**
Au lieu d'écrire `score >= 0.0 and score <= 1.0`, on écrit directement :

```python
0.0 <= score <= 1.0
```

C'est plus lisible, plus proche des mathématiques, et `score` n'est évalué qu'une seule fois.

> **Attention à ne pas confondre** `=` (affectation : range une valeur dans une variable) et `==` (comparaison : teste si deux valeurs sont égales), ni `==` (égalité de valeur) et `is` (identité d'objet en mémoire, réservé en pratique à `None`).

### 3. Opérateurs logiques (`and`, `or`, `not`)

Ils combinent des conditions booléennes selon les tables de vérité classiques :

| `A` | `B` | `A and B` | `A or B` | `not A` |
| :---: | :---: | :---: | :---: | :---: |
| `True` | `True` | `True` | `True` | `False` |
| `True` | `False` | `False` | `True` | `False` |
| `False` | `True` | `False` | `True` | `True` |
| `False` | `False` | `False` | `False` | `True` |

#### L'évaluation en court-circuit (*short-circuit evaluation*)

En Python, `and` et `or` s'arrêtent **dès que le résultat est garanti** :
- Dans `A and B`, si `A` est faux, `B` **n'est jamais évalué**.
- Dans `A or B`, si `A` est vrai, `B` **n'est jamais évalué**.

C'est un outil de défense fondamental en ingénierie pour protéger des opérations risquées :

```python
# Si total == 0, la division correct / total n'est jamais exécutée -> pas de ZeroDivisionError
if total > 0 and (correct / total) >= 0.8:
    ...

# Si confidence is None, la comparaison numérique n'est jamais exécutée -> pas de TypeError
if confidence is not None and confidence >= 0.85:
    ...
```

> **Détail utile** : en Python, `and` et `or` ne renvoient pas forcément `True` ou `False`, mais **le dernier opérande évalué** (ex. `"" or "default"` renvoie `"default"`). C'est pratique pour des valeurs par défaut simples, mais risqué si `0` ou `False` est une valeur valide.

### 4. Priorité des opérateurs (du plus prioritaire au moins prioritaire)

```text
1. Parenthèses : ()
2. Puissance   : **
3. Unaires     : +x, -x
4. Multiplic.  : *, /, //, %
5. Additifs    : +, -
6. Comparaisons: ==, !=, <, <=, >, >=, is, in
7. Logique     : not  >  and  >  or
```

**Règle d'or d'ingénieur** : même si vous connaissez la table de priorité, **ajoutez des parenthèses explicites** dès qu'une expression mêle `and` et `or` ou plusieurs calculs. La lisibilité pour le lecteur humain prime toujours sur la concision.

---

## 3. Pratique / Code

Le script ci-dessous applique les opérateurs arithmétiques au découpage en *batches*, le court-circuit logique à la protection contre la division par zéro et `None`, et les opérateurs logiques à une règle de décision ML.

Le fichier exécutable se trouve dans [`exercises/operators_and_logic.py`](exercises/operators_and_logic.py).

```python
def should_auto_accept(
    confidence: float | None,
    latency_ms: float,
    is_blocked: bool,
    min_confidence: float = 0.85,
    max_latency_ms: float = 200.0,
) -> bool:
    """Décide si une prédiction ML peut être acceptée automatiquement."""
    # Court-circuit : si confidence is None, les comparaisons numériques ne s'exécutent pas.
    valid_confidence = (
        confidence is not None and min_confidence <= confidence <= 1.0
    )
    within_sla = 0.0 < latency_ms <= max_latency_ms
    return valid_confidence and within_sla and not is_blocked
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/06_operators/exercises/operators_and_logic.py"
```

Sortie réelle vérifiée :

```text
=== 1. Opérateurs arithmétiques ===
100 / 32  = 3.1250 (division flottante)
100 // 32 = 3 (lots complets)
100 % 32  = 4 (exemples restants)
2 ** 8    = 256 (puissance)
Priorité  : 2 + 3 * 4 = 14, (2 + 3) * 4 = 20

=== 2. Comparaisons chaînées et court-circuit ===
0.0 <= 0.91 <= 1.0 -> True
safe_accuracy(85, 100) -> 0.85
safe_accuracy(0, 0)    -> 0.00 (pas de ZeroDivisionError)

=== 3. Règle de décision ML (and / or / not) ===
Cas nominal             | conf=0.92 | lat= 45.0 ms -> accepté=True
Confiance trop basse    | conf=0.7  | lat= 45.0 ms -> accepté=False
Latence hors budget     | conf=0.95 | lat=250.0 ms -> accepté=False
Utilisateur bloqué      | conf=0.99 | lat= 30.0 ms -> accepté=False
Score manquant (None)   | conf=None | lat= 30.0 ms -> accepté=False
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier la priorité de `and` sur `or`** | `is_admin or is_valid and not is_banned` est évalué comme `is_admin or (is_valid and not is_banned)`, ce qui peut ouvrir une faille logique. | Toujours parenthéser explicitement les expressions combinant `and` et `or`, ou les nommer dans des variables intermédiaires claires. |
| **Confondre `/` et `//`** | En Python 3, `10 / 2` vaut `5.0` (`float`), alors que `10 // 2` vaut `5` (`int`). De plus, `-7 // 2` vaut `-4` (arrondi vers $-\infty$), pas `-3`. | Utiliser `/` pour les calculs réels et `//` uniquement pour les divisions entières positives (ex. nombre de lots). |
| **Utiliser `^` pour la puissance** | En Python, `^` est l'opérateur bit-à-bit XOR (`2 ^ 3 == 1`), pas l'exponentiation ! | Utiliser `**` pour la puissance (`2 ** 3 == 8`). |
| **Inverser l'ordre dans un court-circuit** | Écrire `(correct / total) > 0.8 and total > 0` déclenche quand même `ZeroDivisionError` avant de vérifier `total > 0`. | Toujours placer la **condition de garde** (`total > 0`, `x is not None`) **à gauche** de `and`. |
| **Utiliser `val = x or default` quand `0` est valide** | Si `x = 0`, `0 or 10` renvoie `10` et écrase silencieusement une mesure ou un hyperparamètre nul. | Préférer `val = default if x is None else x` lorsque `0` ou `False` est autorisé. |

---

## 5. Vérification

### Questions de compréhension

1. Sans exécuter Python, quel est le résultat de `10 - 2 ** 3 * 2` ? Décompose les étapes selon l'ordre de priorité.
2. Pourquoi l'expression `confidence is not None and 0.85 <= confidence <= 1.0` ne lève-t-elle pas d'erreur lorsque `confidence` vaut `None` ?
3. Quelle est la différence entre `7 / 2`, `7 // 2` et `7 % 2` ? Comment les utiliser pour savoir combien de batches complets de taille `64` tiennent dans `500` exemples ?

### Mini-exercice pratique

Modifie [`exercises/operators_and_logic.py`](exercises/operators_and_logic.py) :
1. Ajoute une fonction `needs_human_review(confidence: float | None, is_high_risk: bool) -> bool` qui renvoie `True` si la confiance est `None`, OU si `confidence < 0.70`, OU si `is_high_risk` est `True` et `confidence < 0.95`.
2. Teste cette fonction sur au moins 5 cas limites dans le bloc `if __name__ == "__main__":` et vérifie les résultats en exécutant le script.

---

## 6. À retenir

- En Python 3, `/` produit toujours un `float`, `//` fait la division entière (*floor*), `%` donne le reste et `**` calcule la puissance (jamais `^`).
- Les **comparaisons chaînées** (`0.0 <= score <= 1.0`) rendent les vérifications d'intervalles plus lisibles et idiomatiques.
- Les opérateurs logiques ont une priorité stricte : **`not` > `and` > `or`** ; en cas de doute, parenthéser ou découper en variables nommées.
- L'**évaluation en court-circuit** de `and` et `or` permet d'écrire des gardes sûres (`x is not None and ...`, `total > 0 and ...`).
- Ne jamais confondre `=` (affectation), `==` (égalité de valeur) et `is` (identité, utilisé pour `None`).

---

## Références

- Documentation officielle Python 3 — *Expressions* (sections *Arithmetic conversions*, *Comparisons*, *Boolean operations*, *Operator precedence*) : https://docs.python.org/3/reference/expressions.html
- Documentation officielle Python 3 — *An Informal Introduction to Python* (section *Using Python as a Calculator*) : https://docs.python.org/3/tutorial/introduction.html
