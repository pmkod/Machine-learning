# 3.8. Lire et comprendre un message d'erreur (traceback) et premières techniques de débogage

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3A : Premiers pas
- **Point du sommaire** : `3.8. Lire et comprendre un message d'erreur (traceback) et premières techniques de débogage` (`sources/table_of_contents.md`)

---

## 1. Intuition

Quand un programme Python échoue, il ne se contente pas de dire « Erreur ». Il affiche un **traceback** : un rapport d'exécution détaillé qui indique **quelle erreur s'est produite**, **à quelle ligne exacte**, et **par quel chemin d'appels** le programme y est arrivé.

L'erreur la plus courante chez les débutants est de paniquer face au bloc rouge et de modifier le code au hasard jusqu'à ce que ça « passe ». Un ingénieur fait exactement l'inverse : **il lit le traceback de bas en haut**, formule une hypothèse sur la cause racine, puis vérifie cette hypothèse avec des outils simples (`print`, `assert`, débogueur).

---

## 2. Explication structurée

### 1. Anatomie d'un traceback : toujours lire de bas en haut

Voici un traceback Python réel (généré par le script de la section 3) :

```text
Traceback (most recent call last):                       <-- (3) Sens chronologique : du plus ancien au plus récent
  File ".../debugging_demo.py", line 44, in <module>     <-- Point d'entrée qui a lancé l'appel
    run_buggy_pipeline(raw_scores)
  File ".../debugging_demo.py", line 36, in run_buggy_pipeline
    return compute_mean_buggy(raw_scores)                <-- Fonction intermédiaire
  File ".../debugging_demo.py", line 14, in compute_mean_buggy
    total += val  # TypeError si val est un str !        <-- (2) Ligne exacte où l'exception a été levée
    ^^^^^^^^^^^^                                             (Python 3.11+ souligne la sous-expression fautive)
TypeError: unsupported operand type(s) for +=: 'float' and 'str'  <-- (1) COMMENCER ICI : type + message
```

**Méthode de lecture en 3 étapes :**
1. **La dernière ligne d'abord** : elle donne le **type d'exception** (`TypeError`) et le **message explicatif** (`unsupported operand type(s) for +=: 'float' and 'str'`). En une seconde, on sait qu'on a tenté d'additionner un `float` et un `str`.
2. **Le dernier bloc (`File ..., line ...`)** : c'est l'endroit exact où l'erreur s'est déclenchée (ligne 14, dans `compute_mean_buggy`).
3. **Remonter la pile d'appels (*call stack*)** : si l'erreur survient dans une bibliothèque externe (ex. `pandas`, `numpy`, `scikit-learn`), remonte jusqu'à la **dernière ligne appartenant à ton propre code** : c'est presque toujours là que tu as passé un mauvais argument.

### 2. Les exceptions les plus fréquentes à reconnaître immédiatement

| Exception | Signification | Cause classique |
| :--- | :--- | :--- |
| `SyntaxError` / `IndentationError` | Code mal formé (détecté **avant** l'exécution) | Parenthèse ou guillemet non fermé, `:` oublié, mauvaise indentation |
| `NameError` | Variable ou fonction inconnue | Faute de frappe dans un nom, variable utilisée avant sa définition |
| `TypeError` | Opération appliquée à un type incompatible | `1.5 + "2.0"`, appel d'une fonction avec le mauvais nombre d'arguments |
| `ValueError` | Bon type, mais **valeur** invalide | `int("abc")`, `math.sqrt(-1)` |
| `IndexError` | Indice hors limites d'une séquence | `scores[5]` sur une liste de longueur 3 |
| `KeyError` | Clé absente d'un dictionnaire | `metrics["f1"]` alors que seule `"accuracy"` existe |
| `AttributeError` | Attribut ou méthode inexistant sur cet objet | `None.strip()` (très fréquent quand une fonction a renvoyé `None`) |
| `ZeroDivisionError` | Division ou modulo par zéro | Calcul d'une moyenne sur une liste vide (`sum(x) / len(x)`) |

### 3. La démarche scientifique de débogage (4 étapes)

1. **Reproduire de façon minimale** : isoler le plus petit jeu de données qui déclenche le bug de manière reproductible.
2. **Observer les faits (valeurs ET types)** : utiliser un affichage ciblé avec `f"{var=!r}"` et `type(var).__name__`. Le modificateur `!r` est crucial car il distingue `0.9` (float) de `'0.9'` (str) et révèle les espaces invisibles (`' 0.9 '`).
3. **Poser des garde-fous avec `assert`** : vérifier explicitement les hypothèses critiques (*invariants*), par exemple qu'une liste n'est pas vide ou que des dimensions correspondent (`assert len(y_true) == len(y_pred)`).
4. **Inspecter pas à pas avec `breakpoint()`** : placer `breakpoint()` juste avant la ligne suspecte lance le débogueur intégré `pdb` dans le terminal :
   - `n` (*next*) : exécute la ligne courante ;
   - `s` (*step*) : entre dans la fonction appelée ;
   - `p expr` (*print*) : évalue une variable ou expression ;
   - `c` (*continue*) : reprend l'exécution ; `q` (*quit*) : quitte.

---

## 3. Pratique / Code

Le script ci-dessous déclenche volontairement un `TypeError` dans un mini-pipeline à deux niveaux d'appels, capture et affiche le **traceback réel**, puis montre une version déboguée et sécurisée avec inspection `[DEBUG]` et `assert`.

Le fichier exécutable se trouve dans [`exercises/debugging_demo.py`](exercises/debugging_demo.py).

```python
def compute_mean_buggy(values: list) -> float:
    """Version volontairement buggée : échoue si un élément est une chaîne."""
    total = 0.0
    for val in values:
        total += val  # TypeError si val est un str !
    return total / len(values)


def compute_mean_safe(values: list[str | int | float], debug: bool = False) -> float:
    """Version robuste : convertit explicitement et vérifie les invariants."""
    assert len(values) > 0, "La liste 'values' ne doit pas être vide."

    numeric_values: list[float] = []
    for index, raw_val in enumerate(values):
        converted = float(raw_val)
        if debug:
            print(f"[DEBUG] index={index} | {raw_val=!r} ({type(raw_val).__name__}) -> {converted}")
        numeric_values.append(converted)

    mean_value = sum(numeric_values) / len(numeric_values)
    assert isinstance(mean_value, float)
    return mean_value
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/08_tracebacks_and_debugging/exercises/debugging_demo.py"
```

Sortie réelle vérifiée :

```text
=== 1. Capture d'un traceback réel ===
Traceback (most recent call last):
  File "/Users/mac/Desktop/Learning/Apprentissage machine learning/courses/part_01_computer_science_fundamentals/ch03_python_mastery/08_tracebacks_and_debugging/exercises/debugging_demo.py", line 44, in <module>
    run_buggy_pipeline(raw_scores)
    ~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^
  File "/Users/mac/Desktop/Learning/Apprentissage machine learning/courses/part_01_computer_science_fundamentals/ch03_python_mastery/08_tracebacks_and_debugging/exercises/debugging_demo.py", line 36, in run_buggy_pipeline
    return compute_mean_buggy(raw_scores)
  File "/Users/mac/Desktop/Learning/Apprentissage machine learning/courses/part_01_computer_science_fundamentals/ch03_python_mastery/08_tracebacks_and_debugging/exercises/debugging_demo.py", line 14, in compute_mean_buggy
    total += val  # TypeError si val est un str !
    ^^^^^^^^^^^^
TypeError: unsupported operand type(s) for +=: 'float' and 'str'

=== 2. Débogage ciblé et version corrigée ===
[DEBUG] index=0 | raw_val=0.8 (float) -> 0.8
[DEBUG] index=1 | raw_val='0.90' (str) -> 0.9
[DEBUG] index=2 | raw_val=0.85 (float) -> 0.85
Moyenne calculée proprement : 0.8500
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Masquer l'erreur avec un `except: pass` silencieux** | Le programme ne plante plus mais produit des résultats faux ou corrompus impossibles à diagnostiquer ensuite (bugs silencieux en ML). | Ne jamais avaler une exception sans raison ; corriger la cause racine ou capturer uniquement le type d'exception attendu avec un message explicite. |
| **Ne pas inspecter `repr()` et `type()`** | `print(0.9)` et `print("0.9")` affichent exactement la même chose (`0.9`) à l'écran, ce qui masque les erreurs de type. | Toujours utiliser `print(f"{var=!r} ({type(var).__name__})")` lors d'un diagnostic. |
| **Lire le traceback de haut en bas** | On perd du temps sur les points d'entrée génériques au lieu de voir immédiatement le type d'erreur et la ligne exacte. | Lire **la dernière ligne** d'abord, puis remonter jusqu'à la première frame de ton propre code. |
| **Modifier 3 choses à la fois sans hypothèse** | On ne sait plus quelle modification a corrigé le bug, et on en introduit souvent de nouveaux. | Changer **une seule variable ou ligne à la fois**, vérifier le résultat, puis confirmer la compréhension. |
| **Utiliser `assert` pour valider des entrées utilisateur en production** | Les assertions peuvent être désactivées avec `python3 -O` (mode optimisé). | Réserver `assert` aux invariants internes / débogage, et lever des exceptions explicites (`ValueError`, `TypeError`) pour valider les entrées externes. |

---

## 5. Vérification

### Questions de compréhension

1. Face à un traceback de 15 lignes dont les 10 dernières proviennent d'une bibliothèque externe (`pandas`), par où commences-tu ta lecture et quelle ligne cherches-tu en priorité ?
2. Quelle est la différence entre une `TypeError` et une `ValueError` ? Donne un exemple concret de chacune.
3. Pourquoi `print(f"{x=!r}")` est-il supérieur à `print(x)` pour déboguer des données lues depuis un fichier texte ?

### Mini-exercice pratique

Modifie [`exercises/debugging_demo.py`](exercises/debugging_demo.py) :
1. Teste ce qui se passe si `raw_scores` contient `""` ou `"NA"` dans `compute_mean_safe` : identifie le type d'exception levée et la ligne exacte dans le traceback.
2. Adapte `compute_mean_safe` pour ignorer proprement les valeurs manquantes (`None`, `""`, `"NA"`) tout en levant une `ValueError` explicite si aucune valeur numérique valide ne subsiste.
3. Ré-exécute le script et vérifie qu'il se termine sans erreur.

---

## 6. À retenir

- Un **traceback** est un outil de diagnostic précieux : on le lit **de bas en haut** (type + message d'erreur, puis pile d'appels).
- Les erreurs de syntaxe (`SyntaxError`, `IndentationError`) surviennent **avant** l'exécution ; les exceptions (`TypeError`, `ValueError`, `KeyError`, `AttributeError`, etc.) surviennent **pendant** l'exécution.
- Pour déboguer efficacement : reproduire sur un cas minimal, inspecter **valeur (`!r`) et type**, vérifier les invariants avec `assert`, et utiliser **`breakpoint()`** (`pdb`) pour les bugs plus complexes.
- Ne jamais masquer un bug avec un `try/except` trop large : en Machine Learning, un bug silencieux qui fausse les métriques est bien pire qu'un crash immédiat.

---

## Références

- Documentation officielle Python 3 — *Errors and Exceptions* : https://docs.python.org/3/tutorial/errors.html
- Documentation officielle Python 3 — *Built-in Exceptions* : https://docs.python.org/3/library/exceptions.html
- Documentation officielle Python 3 — *`pdb` — The Python Debugger* : https://docs.python.org/3/library/pdb.html
