# 3.36. Décorateurs et gestionnaires de contexte personnalisés

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3G : Python idiomatique
- **Point du sommaire** : `3.36. Décorateurs et gestionnaires de contexte personnalisés` (`sources/table_of_contents.md`)

---

## 1. Intuition

En ingénierie logicielle et en Machine Learning, deux besoins reviennent sans cesse autour de la logique métier :

1. **Enrichir le comportement d'une fonction sans la modifier** : mesurer son temps d'exécution, journaliser ses appels, mettre son résultat en cache ou la relancer en cas d'erreur réseau. Copier-coller ce code dans chaque fonction pollue la logique et devient vite impossible à maintenir → c'est le rôle des **décorateurs (`@`)**.
2. **Garantir une préparation et un nettoyage automatiques autour d'un bloc de code**, même si une exception survient : fermer un fichier ou une connexion base de données, restaurer une graine aléatoire, désactiver temporairement le calcul de gradients (`with torch.no_grad():`) ou chronométrer une étape d'entraînement → c'est le rôle des **gestionnaires de contexte (`with`)**.

---

## 2. Explication structurée

### Partie A — Les décorateurs

En Python, une fonction est un **objet de première classe** : on peut la passer en argument, la retourner depuis une autre fonction et définir une fonction interne (*closure*) qui l'enveloppe.

Un **décorateur** est simplement une fonction qui prend une fonction `func` en entrée et retourne une nouvelle fonction `wrapper`. La syntaxe `@mon_decorateur` est un sucre syntaxique exact :

```python
@log_call
def compute_f1(p, r):
    ...

# Est strictement équivalent à :
compute_f1 = log_call(compute_f1)
```

#### Anatomie d'un décorateur propre

1. Accepter `*args, **kwargs` dans `wrapper` pour rester compatible avec n'importe quelle signature.
2. Retourner le résultat de `func(*args, **kwargs)`.
3. Appliquer **`@functools.wraps(func)`** sur `wrapper` pour préserver le nom (`__name__`), la docstring (`__doc__`) et la signature de la fonction d'origine.

#### Décorateurs paramétrés

Pour passer des arguments au décorateur (ex. `@retry(max_attempts=3)`), on ajoute un niveau de fonction supplémentaire (une **fabrique de décorateur**) :

```text
retry(max_attempts=3)  -->  retourne decorator(func)  -->  retourne wrapper(*args, **kwargs)
```

#### Décorateurs natifs très utiles à connaître
- `@functools.lru_cache` / `@functools.cache` : mémoïsation automatique des résultats.
- `@property`, `@staticmethod`, `@classmethod` : structuration de classes.
- `@dataclasses.dataclass` : génération automatique de `__init__`, `__repr__`, `__eq__`.

---

### Partie B — Les gestionnaires de contexte (`with`)

L'instruction `with` garantit que la phase de nettoyage est **toujours exécutée**, que le bloc se termine normalement ou qu'il lève une exception.

```text
with manager() as resource:
    │  1. __enter__() exécuté -> valeur assignée à `resource`
    │  2. corps du bloc exécuté
    ▼  3. __exit__(exc_type, exc_val, exc_tb) TOUJOURS exécuté (même en cas d'erreur)
```

Il existe **deux façons** d'écrire un gestionnaire de contexte personnalisé :

| Approche | Comment l'écrire | Quand la choisir |
| :--- | :--- | :--- |
| **Classe (`__enter__` / `__exit__`)** | Définir une classe avec `__enter__(self)` et `__exit__(self, exc_type, exc_val, exc_tb)` | Lorsque le gestionnaire porte un état riche, des méthodes utilitaires ou est réutilisé dans un objet |
| **Générateur (`@contextlib.contextmanager`)** | Une fonction avec un `try: ... yield valeur ... finally: ...` | Pour la majorité des cas simples (chronomètre, répertoire temporaire, état global temporaire) |

**Gestion des exceptions dans `__exit__`** :
- Retourner `False` (ou `None`, le comportement par défaut) **laisse l'exception se propager** normalement.
- Retourner `True` **supprime l'exception** (à utiliser uniquement de façon explicite et documentée, comme `contextlib.suppress`).

---

## 3. Pratique / Code

Le script complet se trouve dans [`exercises/decorators_and_context_demo.py`](exercises/decorators_and_context_demo.py). Il regroupe un décorateur simple (`@log_call`), un décorateur paramétré (`@retry`), un gestionnaire de contexte par classe (`TemporarySeed`, utile pour la reproductibilité ML) et un gestionnaire par `@contextmanager` (`timed_section`).

```python
from collections.abc import Iterator
from contextlib import contextmanager
import functools
import random
import time


def log_call(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        print(f"[log_call] {func.__name__}{args} -> {result}")
        return result
    return wrapper


class TemporarySeed:
    """Fixe temporairement la graine de random puis restaure l'état précédent."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._saved_state = None

    def __enter__(self) -> "TemporarySeed":
        self._saved_state = random.getstate()
        random.seed(self.seed)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self._saved_state is not None:
            random.setstate(self._saved_state)
        return False


@contextmanager
def timed_section(label: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        print(f"[timer] {label} terminé en {elapsed_ms:.2f} ms")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/36_decorators_and_context_managers/exercises/decorators_and_context_demo.py"
```

Sortie vérifiée (la durée exacte en millisecondes varie légèrement selon la machine) :

```text
[log_call] compute_f1(0.8, 0.9) -> 0.8471
Métadonnées préservées : name='compute_f1', doc='Calcule le score F1 à partir de la précision et du rappel.'

[retry] Tentative 1/3 échouée : connexion interrompue
[retry] Tentative 2/3 échouée : connexion interrompue
Résultat final : dataset.csv téléchargé

Tirage reproductible 1 : [82, 15, 4, 95]
Tirage reproductible 2 : [82, 15, 4, 95]
Identiques : True

[timer] somme de 50 000 carrés terminé en 3.29 ms
Somme calculée : 41665416675000
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier `@functools.wraps(func)`** | `func.__name__` devient `'wrapper'`, `__doc__` disparaît, et les outils d'introspection/sérialisation (`pytest`, `pickle`, `help`) se comportent mal. | Toujours décorer le `wrapper` interne avec `@functools.wraps(func)`. |
| **Oublier `try ... finally` autour de `yield` dans `@contextmanager`** | Si une exception survient dans le bloc `with`, le code après `yield` n'est jamais exécuté : la ressource fuit (fichier non fermé, état corrompu). | Toujours placer le nettoyage dans un bloc `finally:` dans un `@contextmanager`. |
| **Retourner `True` par mégarde dans `__exit__`** | Avale silencieusement toutes les exceptions du bloc `with`, masquant des bugs critiques. | Retourner `False` (ou `None`) par défaut ; ne supprimer une exception que si c'est le but explicite du gestionnaire. |
| **Empiler trop de décorateurs complexes** | L'ordre d'exécution devient difficile à suivre (`@A` puis `@B` signifie `A(B(f))`) et les traces d'erreurs s'allongent. | Garder chaque décorateur court, focalisé sur une responsabilité unique (journalisation, cache, retry). |
| **Oublier `return func(...)` dans le `wrapper`** | La fonction décorée retourne toujours `None` au lieu de sa valeur calculée. | Capturer et retourner explicitement `result = func(*args, **kwargs); return result`. |

---

## 5. Vérification

### Questions de compréhension

1. Si tu écris `@A` au-dessus de `@B` au-dessus de `def f(): ...`, dans quel ordre `A` et `B` enveloppent-ils `f` ?
2. Que se passe-t-il dans `timed_section` si on retire le `try ... finally` autour du `yield` et qu'une `ZeroDivisionError` survient dans le bloc `with` ?
3. Pourquoi `TemporarySeed` sauvegarde-t-il `random.getstate()` au lieu de simplement appeler `random.seed(None)` dans `__exit__` ?

### Mini-exercice pratique

Dans [`exercises/decorators_and_context_demo.py`](exercises/decorators_and_context_demo.py) :
1. Écris un décorateur `@validate_probability` qui vérifie que tous les arguments positionnels (`*args`) passés à une fonction sont compris dans `[0.0, 1.0]`, et lève une `ValueError` sinon. Applique-le à `compute_f1` et teste un appel valide puis un appel invalide (`compute_f1(1.5, 0.8)`).
2. Teste `timed_section` avec un bloc qui lève volontairement une `ValueError` (attrapée à l'extérieur du `with`) et vérifie que le message `[timer] ...` est bien affiché malgré l'exception.

---

## 6. À retenir

- Un **décorateur** (`@dec`) enveloppe une fonction pour y ajouter un comportement transverse (logs, timing, retry, cache) sans modifier son code interne.
- Utilise toujours **`@functools.wraps(func)`** dans un décorateur pour préserver le nom, la docstring et les métadonnées de la fonction décorée.
- Un **gestionnaire de contexte** (`with`) garantit l'exécution d'une phase d'initialisation et d'une phase de nettoyage, même en cas d'exception.
- On implémente un gestionnaire de contexte soit avec une classe (`__enter__` / `__exit__`), soit plus concisément avec **`@contextlib.contextmanager`** et un bloc **`try / yield / finally`**.
- Ces deux mécanismes sont omniprésents dans l'écosystème ML Python (PyTorch `torch.no_grad()`, timers d'expériences, gestion de graines aléatoires, mise en cache).

---

## Références

- Documentation officielle Python 3 — *`functools` (`wraps`, `lru_cache`)* : https://docs.python.org/3/library/functools.html
- Documentation officielle Python 3 — *`contextlib` (`contextmanager`)* : https://docs.python.org/3/library/contextlib.html
- Documentation officielle Python 3 — *Data Model: With Statement Context Managers* : https://docs.python.org/3/reference/datamodel.html#context-managers
- PEP 318 — *Decorators for Functions and Methods* : https://peps.python.org/pep-0318/
- PEP 343 — *The "with" Statement* : https://peps.python.org/pep-0343/
