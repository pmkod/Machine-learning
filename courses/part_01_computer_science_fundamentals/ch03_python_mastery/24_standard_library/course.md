# 3.24. Tour d'horizon de la bibliothèque standard utile (`math`, `random`, `datetime`, `collections`, `itertools`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3D : Fonctions et organisation
- **Point du sommaire** : `3.24. Tour d'horizon de la bibliothèque standard utile (`math`, `random`, `datetime`, `collections`, `itertools`)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Python est célèbre pour sa philosophie **« piles incluses »** (*batteries included*) : avant même d'installer NumPy, pandas ou scikit-learn, Python livre d'origine une **bibliothèque standard** riche, rapide (souvent implémentée en C) et rigoureusement testée.

Un ingénieur ML efficace ne réinvente pas la roue pour compter la distribution des classes d'un dataset, générer toutes les combinaisons d'hyperparamètres d'un *grid search*, horodater un run d'expérience ou mélanger des échantillons de manière reproductible. Connaître cinq modules clés — `math`, `random`, `datetime`, `collections` et `itertools` — te permet d'écrire du code plus court, plus fiable et plus performant dès le Python pur.

---

## 2. Explication structurée

### Vue d'ensemble des 5 modules incontournables

| Module | Rôle principal | Outils essentiels à connaître | Cas d'usage typique en ML |
| :--- | :--- | :--- | :--- |
| **`math`** | Fonctions mathématiques scalaires en virgule flottante | `exp`, `log`, `sqrt`, `isclose`, `isfinite`, `inf`, `nan` | Sigmoïde, log-loss, comparaison sûre de flottants, détection de `NaN`/`inf`. |
| **`random`** | Génération pseudo-aléatoire reproductible | `Random(seed)`, `shuffle`, `sample`, `choice`, `uniform` | Mélange de dataset, split train/val, échantillonnage aléatoire reproductible. |
| **`datetime`** | Dates, heures, fuseaux horaires et durées | `datetime`, `timezone.utc`, `timedelta`, `isoformat()` | Horodatage de logs/runs, calcul de durée d'entraînement, features temporelles. |
| **`collections`** | Structures de données spécialisées haut niveau | `Counter`, `defaultdict`, `deque`, `namedtuple` | Compter les classes/tokens, regrouper des métriques par modèle, fenêtres glissantes. |
| **`itertools`** | Blocs combinatoires et itération paresseuse (*lazy*) | `product`, `combinations`, `islice`, `chain`, `groupby` | Grilles d'hyperparamètres (*grid search*), paires d'éléments, parcours sans surconsommer la RAM. |

### Zoom sur les bonnes pratiques de chaque module

1. **`math`** : travaille sur des nombres scalaires (pour des tableaux vectorisés, on passera à NumPy en Partie 4). Utilise `math.isclose(a, b)` plutôt que `a == b` pour comparer deux flottants.
2. **`random`** : pour la **reproductibilité** en ML, fixe toujours une graine (*seed*). Encore mieux : crée une instance isolée `rng = random.Random(42)` plutôt que de modifier l'état global avec `random.seed(42)`, afin qu'un autre module ne perturbe pas ta séquence aléatoire.
   - *Note de sécurité* : `random` est pseudo-aléatoire (algorithme Mersenne Twister) et **ne convient pas à la cryptographie** (mots de passe, tokens) — pour cela, Python fournit le module `secrets`.
3. **`datetime`** : privilégie les dates **conscientes du fuseau horaire** (*timezone-aware*) en UTC (`datetime.now(timezone.utc)`) et le format standard ISO 8601 (`isoformat()`), qui se trie alphabétiquement et évite toute ambiguïté entre `01/02` et `02/01`.
4. **`collections`** :
   - `Counter(iterable)` compte instantanément les occurrences et offre `.most_common(k)`.
   - `defaultdict(list)` supprime le bruit répétitif des `if key not in d: d[key] = []`.
   - `deque(maxlen=k)` maintient efficacement une fenêtre glissante des `k` dernières pertes (*moving average*) en $O(1)$ aux deux extrémités.
5. **`itertools`** : retourne des **itérateurs paresseux** qui génèrent les éléments à la demande sans tout charger en mémoire. `itertools.product(lrs, depths)` remplace élégamment des boucles `for` imbriquées pour un *grid search*.

---

## 3. Pratique / Code

Le script [`exercises/stdlib_ml_toolkit.py`](exercises/stdlib_ml_toolkit.py) met en œuvre ces 5 modules sur des micro-tâches typiques d'un ingénieur ML.

```python
from collections import Counter, defaultdict
from datetime import datetime, timezone
import itertools
import math
import random


def demo_math() -> None:
    z = 1.5
    sigmoid = 1.0 / (1.0 + math.exp(-z))
    log_loss_pos = -math.log(sigmoid)
    print(f"[math] sigmoid({z}) = {sigmoid:.4f} | -log(p) = {log_loss_pos:.4f}")


def demo_random() -> None:
    rng = random.Random(42)
    dataset = [f"sample_{i}" for i in range(1, 9)]
    shuffled = dataset.copy()
    rng.shuffle(shuffled)
    train_set, val_set = shuffled[:6], shuffled[6:]
    print(f"[random] train ({len(train_set)}) : {train_set}")
    print(f"[random] val   ({len(val_set)}) : {val_set}")


def demo_collections() -> None:
    labels = ["cat", "dog", "cat", "bird", "cat", "dog"]
    class_counts = Counter(labels)
    print(f"[collections] Distribution : {dict(class_counts)} | Majoritaire : {class_counts.most_common(1)[0]}")

    metrics_by_model: defaultdict[str, list[float]] = defaultdict(list)
    for model, score in [("logreg", 0.81), ("rf", 0.88), ("logreg", 0.83), ("rf", 0.90)]:
        metrics_by_model[model].append(score)
    print(f"[collections] Scores regroupés : {dict(metrics_by_model)}")


def demo_itertools() -> None:
    learning_rates = [0.01, 0.1]
    max_depths = [3, 5]
    grid = list(itertools.product(learning_rates, max_depths))
    print(f"[itertools] Grille ({len(grid)} combinaisons) : {grid}")
```

Pour exécuter le script depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/24_standard_library/exercises/stdlib_ml_toolkit.py"
```

Sortie réelle vérifiée :

```text
[math] sigmoid(1.5) = 0.8176 | -log(p) = 0.2014
[random] train (6) : ['sample_4', 'sample_5', 'sample_7', 'sample_8', 'sample_3', 'sample_6']
[random] val   (2) : ['sample_1', 'sample_2']
[datetime] Début UTC : 2026-01-15T14:30:00+00:00 | Durée : 0:12:30
[collections] Distribution : {'cat': 3, 'dog': 2, 'bird': 1} | Majoritaire : ('cat', 3)
[collections] Scores regroupés : {'logreg': [0.81, 0.83], 'rf': [0.88, 0.9]}
[itertools] Grille (4 combinaisons) : [(0.01, 3), (0.01, 5), (0.1, 3), (0.1, 5)]
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier la graine aléatoire (`seed`) ou utiliser l'état global `random.seed()`** | Tes splits train/val changent à chaque exécution (impossible de comparer deux modèles équitablement). | Utiliser un générateur local `rng = random.Random(42)` et consigner la graine dans la config d'expérience. |
| **Utiliser `datetime.now()` sans fuseau horaire (*naive datetime*)** | Comparer ou agréger des logs venant de machines/serveurs dans des fuseaux différents introduit des décalages silencieux. | Toujours stocker et logger en UTC : `datetime.now(timezone.utc)` et formater en ISO 8601. |
| **Convertir un gros itérateur `itertools` en `list(...)` inutilement** | Détruit l'avantage mémoire de l'évaluation paresseuse (peut saturer la RAM sur des millions de combinaisons). | Itérer directement dessus avec `for combo in itertools.product(...):` ou limiter avec `itertools.islice`. |
| **Tester l'égalité exacte entre flottants (`0.1 + 0.2 == 0.3`)** | En virgule flottante IEEE 754, `0.1 + 0.2` vaut `0.30000000000000004`, donc l'égalité échoue. | Utiliser `math.isclose(a, b, rel_tol=1e-9)`. |
| **Utiliser `random` pour générer un token secret ou un mot de passe** | Le générateur Mersenne Twister est prédictible si l'on observe suffisamment de sorties. | Utiliser le module standard `secrets` pour tout besoin de sécurité. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi est-il préférable d'utiliser `rng = random.Random(42)` plutôt que `random.seed(42)` dans un projet comportant plusieurs modules ?
2. Quelle différence existe-t-il entre un `dict` classique et un `collections.defaultdict(list)` lorsqu'on accède à une clé absente ?
3. Pourquoi `itertools.product` est-il généralement meilleur que de matérialiser une grande liste de combinaisons en mémoire ?

### Mini-exercice pratique

Enrichis [`exercises/stdlib_ml_toolkit.py`](exercises/stdlib_ml_toolkit.py) avec deux petites fonctions :
1. `rolling_average(losses: list[float], window: int = 3) -> list[float]` utilisant `collections.deque(maxlen=window)` pour calculer la moyenne glissante des pertes à chaque étape.
2. `build_grid(params: dict[str, list[object]]) -> list[dict[str, object]]` utilisant `itertools.product` pour transformer `{"lr": [0.01, 0.1], "depth": [3, 5]}` en liste de dictionnaires `[{"lr": 0.01, "depth": 3}, ...]`.

---

## 6. À retenir

- La **bibliothèque standard Python** couvre déjà une grande partie des besoins quotidiens d'un ingénieur ML sans aucune dépendance externe.
- `math` fournit les fonctions scalaires et des garde-fous numériques (`isclose`, `isfinite`).
- `random.Random(seed)` assure la **reproductibilité** des mélanges et échantillonnages (et on utilise `secrets` pour la sécurité).
- `datetime` en **UTC** (`timezone.utc`) et format **ISO 8601** garantit des horodatages fiables entre machines.
- `collections` (`Counter`, `defaultdict`, `deque`) et `itertools` (`product`, `islice`, `chain`) rendent le code plus expressif, plus rapide et économe en mémoire.

---

## Références

- Documentation officielle Python 3 — *La bibliothèque standard* : https://docs.python.org/fr/3/library/index.html
- Documentation officielle Python 3 — Modules [`math`](https://docs.python.org/fr/3/library/math.html), [`random`](https://docs.python.org/fr/3/library/random.html), [`datetime`](https://docs.python.org/fr/3/library/datetime.html), [`collections`](https://docs.python.org/fr/3/library/collections.html) et [`itertools`](https://docs.python.org/fr/3/library/itertools.html).
