# 3.32. Méthodes spéciales (*dunder methods* : `__str__`, `__repr__`, `__len__`, `__eq__`) et `dataclasses`

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3F : POO
- **Point du sommaire** : `3.32. Méthodes spéciales (dunder methods : __str__, __repr__, __len__, __eq__) et dataclasses` (`sources/table_of_contents.md`)

---

## 1. Intuition

Quand vous créez une classe Python simple et que vous l'affichez avec `print(mon_objet)`, Python répond par défaut quelque chose comme `<__main__.FeatureBatch object at 0x104a8c310>`. De même, `len(mon_objet)` lève une erreur, et `objet_a == objet_b` renvoie `False` même si leurs données sont identiques (car Python compare par défaut leur adresse mémoire).

Pourquoi les objets natifs de Python (`list`, `dict`, `Path`, `Tensor`, `DataFrame`) sont-ils si agréables à utiliser avec `print()`, `len()` ou `==` ? Parce qu'ils implémentent le **modèle de données Python** via des **méthodes spéciales**, appelées ***dunder methods*** (*double underscore*, comme `__len__`).

Et lorsqu'une classe sert principalement à stocker des données structurées (une configuration d'expérience ML, des métriques, un enregistrement), écrire à la main `__init__`, `__repr__` et `__eq__` devient vite répétitif. C'est précisément pour cela que Python fournit le module standard **`dataclasses`**, qui génère automatiquement ce code proprement.

---

## 2. Explication structurée

### Les 4 méthodes spéciales incontournables

On n'appelle presque jamais une *dunder method* directement (on écrit `len(x)`, pas `x.__len__()`). C'est l'interpréteur Python qui l'invoque automatiquement lorsque vous utilisez une syntaxe ou une fonction intégrée.

| Méthode spéciale | Déclenchée par | Rôle et bonne pratique |
| :--- | :--- | :--- |
| `__repr__(self)` | `repr(obj)`, console interactive, débogueur, affichage dans une liste `[obj]` | Représentation **technique et non ambiguë** pour le développeur (idéalement proche d'un appel valide : `FeatureBatch(batch_id='train_01', ...)`). **À implémenter en priorité.** |
| `__str__(self)` | `str(obj)`, `print(obj)`, f-strings `f"{obj}"` | Représentation **lisible pour un humain** (logs, messages utilisateur). Si absent, Python se rabat automatiquement sur `__repr__`. |
| `__len__(self)` | `len(obj)`, et aussi `bool(obj)` (si `__bool__` est absent) | Retourne un entier `>= 0` représentant la taille du conteneur (nombre d'échantillons d'un dataset ou d'un batch). |
| `__eq__(self, other)` | `a == b` (et `a != b` par déduction) | Compare la **valeur** de deux objets au lieu de leur identité mémoire (`is`). Retourner `NotImplemented` (et non `False`) si `other` n'est pas du bon type. |

**Nuance importante entre `==` et `is` :**
- `a == b` teste l'**égalité de contenu** (déléguée à `__eq__`).
- `a is b` teste l'**identité mémoire** (est-ce exactement le même objet ?).

### Le décorateur `@dataclass` (PEP 557)

Introduit dans Python 3.7 (`from dataclasses import dataclass, field`), `@dataclass` inspecte les annotations de type de la classe et génère automatiquement `__init__`, `__repr__` et `__eq__`.

```python
@dataclass(frozen=True)
class ExperimentConfig:
    model_name: str
    learning_rate: float = 0.001
    epochs: int = 10
```

Options essentielles à connaître :
- **`frozen=True`** : rend l'instance **immuable** après création (toute réaffectation lève `FrozenInstanceError`) et génère aussi `__hash__` si tous les champs sont immuables — idéal pour des configurations d'expériences ML qu'on ne veut jamais altérer par accident en cours de run.
- **`field(default_factory=list)`** : obligatoire pour les valeurs par défaut **mutables** (`list`, `dict`, `set`). Contrairement aux classes classiques où l'on peut se piéger en silence, `@dataclass` **refuse** `losses: list[float] = []` dès la définition de la classe (`ValueError`).
- **`order=True`** : génère aussi `<`, `<=`, `>`, `>=` (pratique pour trier des résultats par score).

---

## 3. Pratique / Code

L'exemple suivant présente d'abord une classe personnalisée `FeatureBatch` implémentant les 4 *dunder methods*, puis deux `dataclasses` complémentaires : une configuration immuable (`ExperimentConfig`) et un suivi mutable sécurisé avec `default_factory` (`RunTracker`).

Le fichier exécutable se trouve dans [`exercises/dunder_dataclasses_demo.py`](exercises/dunder_dataclasses_demo.py).

```python
"""Démonstration 3.32 : Méthodes spéciales (dunder) et dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field


class FeatureBatch:
    """Lot de vecteurs numériques implémentant des méthodes spéciales clés."""

    def __init__(self, batch_id: str, rows: list[list[float]]) -> None:
        self.batch_id = batch_id
        self.rows = rows

    def __repr__(self) -> str:
        """Représentation non ambiguë destinée aux développeurs et au débogage."""
        return f"FeatureBatch(batch_id={self.batch_id!r}, rows={self.rows!r})"

    def __str__(self) -> str:
        """Représentation lisible destinée à l'utilisateur final (logs, print)."""
        return f"Lot '{self.batch_id}' ({len(self)} échantillons)"

    def __len__(self) -> int:
        """Permet d'utiliser len(batch) et bool(batch)."""
        return len(self.rows)

    def __eq__(self, other: object) -> bool:
        """Compare deux lots par leur contenu plutôt que par leur adresse mémoire."""
        if not isinstance(other, FeatureBatch):
            return NotImplemented
        return self.batch_id == other.batch_id and self.rows == other.rows


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration immuable d'une expérience ML générée via @dataclass."""

    model_name: str
    learning_rate: float = 0.001
    epochs: int = 10
    tags: tuple[str, ...] = ("baseline",)


@dataclass
class RunTracker:
    """Suivi mutable d'une exécution utilisant default_factory pour une liste."""

    run_name: str
    losses: list[float] = field(default_factory=list)

    def log_loss(self, value: float) -> None:
        self.losses.append(value)


if __name__ == "__main__":
    batch_a = FeatureBatch("train_01", [[1.0, 2.0], [3.0, 4.0]])
    batch_b = FeatureBatch("train_01", [[1.0, 2.0], [3.0, 4.0]])

    print("str(batch_a)         :", str(batch_a))
    print("repr(batch_a)        :", repr(batch_a))
    print("len(batch_a)         :", len(batch_a))
    print("batch_a == batch_b   :", batch_a == batch_b)
    print("batch_a is batch_b   :", batch_a is batch_b)

    cfg1 = ExperimentConfig(model_name="logreg", learning_rate=0.01)
    cfg2 = ExperimentConfig(model_name="logreg", learning_rate=0.01)
    print("Dataclass repr       :", cfg1)
    print("cfg1 == cfg2         :", cfg1 == cfg2)

    # Preuve d'indépendance des listes créées avec default_factory
    run1 = RunTracker("run_a")
    run2 = RunTracker("run_b")
    run1.log_loss(0.82)
    run1.log_loss(0.61)
    print("run1                 :", run1)
    print("run2 (indépendant)   :", run2)
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/32_dunder_methods_and_dataclasses/exercises/dunder_dataclasses_demo.py"
```

Sortie vérifiée :

```text
str(batch_a)         : Lot 'train_01' (2 échantillons)
repr(batch_a)        : FeatureBatch(batch_id='train_01', rows=[[1.0, 2.0], [3.0, 4.0]])
len(batch_a)         : 2
batch_a == batch_b   : True
batch_a is batch_b   : False
Dataclass repr       : ExperimentConfig(model_name='logreg', learning_rate=0.01, epochs=10, tags=('baseline',))
cfg1 == cfg2         : True
run1                 : RunTracker(run_name='run_a', losses=[0.82, 0.61])
run2 (indépendant)   : RunTracker(run_name='run_b', losses=[])
```

**Note pratique :** dans `__repr__`, le spécificateur `!r` dans `f"{self.batch_id!r}"` insère automatiquement les guillemets autour des chaînes (`'train_01'`), ce qui évite toute ambiguïté visuelle.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Définir `__str__` sans définir `__repr__`** | Dans un débogueur, une liste ou un traceback, Python affiche toujours `<Objet at 0x...>`, ce qui rend le diagnostic pénible. | Toujours définir `__repr__` en premier ; ajouter `__str__` uniquement si un affichage plus convivial est utile. |
| **Retourner `False` au lieu de `NotImplemented` dans `__eq__`** | Empêche Python de tenter la comparaison symétrique (`other.__eq__(self)`) avec une sous-classe ou un autre type compatible. | Renvoyer `NotImplemented` quand `not isinstance(other, MaClasse)`. |
| **Définir `__eq__` sur une classe mutable et la mettre dans un `set` ou comme clé de `dict`** | Dès que `__eq__` est défini sans `__hash__`, Python met `__hash__ = None` (`TypeError: unhashable type`). | Utiliser `@dataclass(frozen=True)` si l'objet doit servir de clé de dictionnaire ou appartenir à un `set`. |
| **Écrire `items: list[int] = []` dans une `dataclass`** | Partagerait la même liste entre toutes les instances (Python lève volontairement une `ValueError`). | Utiliser `field(default_factory=list)` (ou un `tuple` immuable si la collection n'a pas vocation à changer). |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence d'usage entre `__repr__` et `__str__`, et que fait `print(obj)` si seul `__repr__` est défini ?
2. Pourquoi `batch_a == batch_b` vaut-il `True` alors que `batch_a is batch_b` vaut `False` ?
3. Pourquoi `@dataclass` impose-t-il `field(default_factory=list)` au lieu d'accepter `losses: list[float] = []` ?

### Mini-exercice pratique

Complète [`exercises/dunder_dataclasses_demo.py`](exercises/dunder_dataclasses_demo.py) :
1. Ajoute une méthode `__getitem__(self, index: int) -> list[float]` à `FeatureBatch` pour pouvoir accéder directement à une ligne avec `batch_a[0]` (et itérer dessus avec `for row in batch_a:`).
2. Crée une `@dataclass(frozen=True)` nommée `EvalMetrics` contenant `accuracy: float`, `f1: float` et `split: str = "val"`, puis vérifie dans `if __name__ == "__main__":` qu'essayer de modifier `metrics.f1 = 0.99` lève bien une exception (`FrozenInstanceError` / `AttributeError`).

---

## 6. À retenir

- Les **méthodes spéciales (*dunder methods*)** intègrent vos classes au modèle de données Python (`print`, `repr`, `len`, `==`, indexation, etc.).
- `__repr__` cible les développeurs (débogage non ambigu) ; `__str__` cible les humains (affichage lisible).
- `__len__` rend l'objet compatible avec `len()` (et `bool()`), et `__eq__` définit l'égalité par contenu (en renvoyant `NotImplemented` pour les types inconnus).
- `@dataclass` élimine le code répétitif (`__init__`, `__repr__`, `__eq__`) pour les objets centrés sur les données (configurations, métriques, résultats).
- Utiliser `frozen=True` pour les configurations immuables et `field(default_factory=...)` pour les valeurs par défaut mutables.

---

## Références

- Documentation officielle Python 3 — *Data model* (méthodes spéciales) : https://docs.python.org/3/reference/datamodel.html
- Documentation officielle Python 3 — Module `dataclasses` : https://docs.python.org/3/library/dataclasses.html
- PEP 557 — *Data Classes* : https://peps.python.org/pep-0557/
- Luciano Ramalho, *Fluent Python* (2e éd., O'Reilly) — Chapitre 1 (*The Python Data Model*) et Chapitre 5 (*Data Class Builders*).
