# 3.38. Débogage avancé (débogueur VS Code) et premiers tests unitaires (`assert` et bases de `pytest`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3G/3H : Qualité et Projets
- **Point du sommaire** : `3.38. Débogage avancé (débogueur VS Code) et premiers tests unitaires (`assert` et bases de `pytest`)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Lorsqu'un script produit un mauvais résultat (une métrique aberrante, une valeur `NaN`, une liste vide), le réflexe débutant consiste à disperser des `print()` partout, relancer le programme dix fois, puis oublier d'enlever ces `print()`. Cette méthode fonctionne pour un script de 20 lignes, mais devient lente et chaotique sur un pipeline de données réel.

Deux pratiques d'ingénieur changent radicalement la façon de travailler :
1. **Le débogueur interactif** (dans VS Code ou via `breakpoint()` / `pdb`) : mettre le programme en *pause* à un endroit précis pour inspecter l'état exact de toutes les variables et avancer ligne par ligne.
2. **Les tests unitaires** (`assert` et `pytest`) : écrire de petites vérifications automatisées qui prouvent qu'une fonction se comporte correctement sur des cas normaux **et** des cas limites — et qui se relancent en une seconde après chaque modification pour éviter les régressions.

---

## 2. Explication structurée

### Débogage méthodique avec le débogueur VS Code (et `pdb`)

Avant même de lancer le débogueur, un bon diagnostic suit une démarche scientifique :
1. **Reproduire** le bug de manière déterministe sur une entrée minimale.
2. **Formuler une hypothèse** sur l'origine de l'écart entre le comportement attendu et observé.
3. **Observer l'état réel** au moment clé plutôt que deviner.

Dans le **débogueur VS Code** (onglet *Run and Debug* ou touche `F5`), les commandes essentielles sont :

| Concept / Action | Rôle concret |
| :--- | :--- |
| **Point d'arrêt (*Breakpoint*)** | Met l'exécution en pause juste avant la ligne marquée d'un point rouge. |
| **Point d'arrêt conditionnel** | Ne met en pause que si une expression est vraie (ex. `i == 500` ou `span == 0`). Indispensable dans les boucles. |
| **Step Over (`F10`)** | Exécute la ligne courante sans entrer dans le détail des fonctions appelées. |
| **Step Into (`F11`)** | Entre à l'intérieur de la fonction appelée sur la ligne courante. |
| **Step Out (`Shift+F11`)** | Termine la fonction courante et remonte à l'appelant. |
| **Variables / Watch / Call Stack** | Affiche les variables locales, surveille une expression (`len(values)`), et montre la pile d'appels qui a mené jusqu'ici. |

En terminal (sans IDE), Python intègre le débogueur standard **`pdb`** via la fonction intégrée `breakpoint()` (commandes clés : `n` pour *next*, `s` pour *step*, `c` pour *continue*, `p expr` pour afficher une variable, `q` pour quitter).

### Premiers tests unitaires : de `assert` à `pytest`

L'instruction `assert condition, "message"` vérifie une condition et lève `AssertionError` si elle est fausse. C'est la brique de base des tests en Python.

Un bon test unitaire suit le schéma **AAA** (*Arrange, Act, Assert*) :
```text
Arrange (Préparer)  -> construire les données d'entrée et le résultat attendu
Act     (Agir)      -> appeler la fonction testée
Assert  (Vérifier)  -> contrôler la sortie (ou l'exception levée)
```

**`pytest`** est le framework de test de référence dans l'écosystème Python et ML. Ses conventions principales :
- **Découverte automatique** : il trouve tout fichier nommé `test_*.py` (ou `*_test.py`) et exécute toute fonction nommée `test_*()`.
- **Diagnostics enrichis** : en cas d'échec d'un `assert a == b`, `pytest` affiche précisément les valeurs de `a` et `b` et leur différence.
- **Test des exceptions** : `with pytest.raises(ValueError): ...` vérifie proprement qu'une fonction rejette une entrée invalide.
- **Paramétrage (`@pytest.mark.parametrize`)** : exécute le même test sur plusieurs jeux d'entrées/sorties sans dupliquer le code.
- **Fixtures (`@pytest.fixture`)** : prépare des données ou ressources réutilisables (ex. un petit jeu de données synthétique) et les nettoie automatiquement.

En Machine Learning, les tests unitaires sont précieux pour valider le **prétraitement** (normalisation, encodage, découpage train/test sans fuite de données, formes de tenseurs) avant de lancer un entraînement coûteux.

---

## 3. Pratique / Code

Le script [`exercises/test_preprocessing.py`](exercises/test_preprocessing.py) implémente deux fonctions de prétraitement (`min_max_scale` et `clip_values`) ainsi que 5 tests unitaires couvrant les cas nominaux, les cas limites (valeurs constantes) et les cas d'erreur (liste vide, bornes inversées).

```python
def min_max_scale(values: Sequence[float]) -> list[float]:
    """Normalise une séquence numérique dans l'intervalle [0.0, 1.0]."""
    if not values:
        raise ValueError("La séquence ne doit pas être vide.")

    min_val = min(values)
    max_val = max(values)
    span = max_val - min_val

    if span == 0.0:
        return [0.0 for _ in values]

    return [(x - min_val) / span for x in values]


def test_min_max_scale_constant_values() -> None:
    """Cas limite : toutes les valeurs sont identiques (pas de ZeroDivisionError)."""
    assert min_max_scale([5.0, 5.0, 5.0]) == [0.0, 0.0, 0.0]
```

Le fichier fonctionne directement avec `python3` (bibliothèque standard uniquement) **et** est compatible avec `pytest` si celui-ci est installé dans votre environnement virtuel.

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/38_debugging_and_pytest/exercises/test_preprocessing.py"
```

Sortie observée :

```text
[PASS] test_min_max_scale_standard
[PASS] test_min_max_scale_constant_values
[PASS] test_min_max_scale_empty_raises
[PASS] test_clip_values_bounds
[PASS] test_clip_values_invalid_bounds

Succès : 5/5 tests passés.
```

Si `pytest` est installé dans votre environnement, la commande `pytest "courses/part_01_computer_science_fundamentals/ch03_python_mastery/38_debugging_and_pytest/exercises/test_preprocessing.py"` découvrira et exécutera automatiquement les 5 mêmes fonctions `test_*`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Utiliser `assert` pour valider des données en production** | L'option `python -O` désactive toutes les instructions `assert` ! | Réserver `assert` aux tests (et invariants internes) ; lever explicitement `ValueError` / `TypeError` dans le code applicatif. |
| **Comparer des flottants avec `==` sans tolérance** | En arithmétique IEEE 754, `0.1 + 0.2 == 0.3` vaut `False`. | Utiliser `math.isclose(a, b)`, `abs(a - b) < 1e-9` ou `pytest.approx(expected)`. |
| **Ne tester que le « chemin heureux » (*happy path*)** | Les bugs en production viennent presque toujours des cas limites : liste vide, `NaN`, division par zéro, valeurs négatives. | Écrire systématiquement au moins un test nominal, un test de cas limite et un test d'erreur par fonction critique. |
| **Oublier un `breakpoint()` dans le code commité** | Bloque l'exécution en production ou dans la CI. | Relire son `git diff` avant de commiter et utiliser des points d'arrêt dans l'IDE plutôt que modifier le code source. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi un point d'arrêt conditionnel est-il particulièrement utile lorsqu'un bug n'apparaît qu'à la 800e itération d'une boucle ?
2. Pourquoi ne doit-on pas utiliser `assert len(values) > 0` comme unique mécanisme de validation dans une fonction exposée en production ?
3. Comment `pytest` repère-t-il automatiquement les fichiers et fonctions de tests à exécuter ?

### Mini-exercice pratique

Dans [`exercises/test_preprocessing.py`](exercises/test_preprocessing.py) :
1. Ajoute une fonction `z_score_scale(values: Sequence[float]) -> list[float]` qui centre et réduit une séquence (`(x - mean) / std`), en gérant proprement le cas d'une liste vide (`ValueError`) et le cas d'un écart-type nul (renvoyer `[0.0, ...]`).
2. Écris trois fonctions de test (`test_z_score_scale_standard`, `test_z_score_scale_constant`, `test_z_score_scale_empty`) en utilisant `math.isclose` pour les comparaisons flottantes, puis ajoute-les à `run_all_tests()`.

---

## 6. À retenir

- Un **débogueur interactif** (VS Code ou `breakpoint()` / `pdb`) permet d'inspecter l'état réel du programme pas à pas sans polluer le code avec des `print()`.
- Les **tests unitaires** vérifient des unités isolées selon la structure **Arrange – Act – Assert** et préviennent les régressions.
- `pytest` automatise la découverte (`test_*.py`, `test_*()`), enrichit les rapports d'erreurs et propose des outils puissants (`pytest.raises`, `pytest.approx`, fixtures, paramétrage).
- Les comparaisons de nombres flottants exigent une tolérance (`math.isclose` / `pytest.approx`).
- Ne jamais confondre `assert` (outil de test) et validation défensive (`if ...: raise ValueError(...)`).

---

## Références

- Documentation officielle Python — Module `pdb` (*The Python Debugger*) et fonction intégrée `breakpoint()`.
- Documentation officielle `pytest` — *Get Started*, *Assertions*, *Fixtures*, *Parametrizing tests* (docs.pytest.org).
- Documentation officielle Visual Studio Code — *Python debugging in VS Code* (code.visualstudio.com).
