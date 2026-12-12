# 3.30. Encapsulation, conventions de visibilité et décorateur `@property`

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3F : POO
- **Point du sommaire** : `3.30. Encapsulation, conventions de visibilité et décorateur @property` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imaginez une classe `TrainingConfig` qui stocke les hyperparamètres d'un entraînement : `learning_rate` et `batch_size`. Si n'importe quelle partie du code peut écrire directement :

```python
cfg.learning_rate = -0.5
cfg.batch_size = 0
```

l'objet accepte silencieusement un état absurde. L'erreur ne surgira que 20 minutes plus tard, au milieu d'une boucle d'entraînement (division par zéro ou divergence numérique), loin de la ligne fautive.

L'**encapsulation** consiste à :
1. **Protéger les invariants** d'un objet (les règles qui doivent toujours rester vraies, comme `0 < learning_rate <= 1`).
2. **Séparer l'interface publique** (ce que l'utilisateur de la classe est censé utiliser) **des détails internes** (ce que l'auteur de la classe peut refactorer librement sans casser le code des appelants).

En Python, plutôt que d'imposer des méthodes verbeuses `get_learning_rate()` / `set_learning_rate()` dès le départ (comme en Java), on accède directement aux attributs, et l'on utilise le décorateur **`@property`** dès qu'une validation, un calcul dynamique ou une protection en lecture seule devient nécessaire.

---

## 2. Explication structurée

### Conventions de visibilité en Python

Contrairement à Java ou C++, Python n'a pas de mots-clés `public`, `protected` ou `private` strictement verrouillés par le compilateur. La philosophie Python est résumée par la formule *« We are all consenting adults here »* : la visibilité repose sur des **conventions claires**.

| Préfixe | Exemple | Signification | Comportement de Python |
| :--- | :--- | :--- | :--- |
| Aucun | `self.learning_rate` | **Public** : fait partie de l'API officielle de la classe. | Accès libre en lecture/écriture (ou contrôlé par `@property`). |
| `_` (simple) | `self._dataset_size` | **Interne / Protégé** : détail d'implémentation, susceptible de changer. | Aucun blocage technique, mais signale aux développeurs et linters de ne pas y toucher hors de la classe (et sous-classes). |
| `__` (double, sans `__` final) | `self.__api_secret` | **Name mangling** (évitement de collision lors de l'héritage). | Python renomme automatiquement l'attribut en `_NomClasse__api_secret`. |

**Point crucial sur `__attribut` (name mangling) :**
Le double underscore ne rend **pas** un attribut véritablement inaccessible ou sécurisé (on peut toujours lire `obj._TrainingConfig__api_secret`). Son vrai rôle technique est d'éviter qu'une sous-classe écrase accidentellement un attribut interne portant le même nom dans une classe parente. En pratique, dans 95 % des cas, le simple underscore `_attribut` est préférable.

### Le décorateur `@property` : interface simple, contrôle strict

Le décorateur `@property` transforme une méthode en **attribut géré**. L'appelant continue d'écrire `cfg.learning_rate` ou `cfg.learning_rate = 0.01`, exactement comme pour un attribut normal, mais Python exécute en coulisses vos méthodes de lecture (*getter*) et d'écriture (*setter*).

```text
Lecture  : x = cfg.learning_rate       ──► exécute @property def learning_rate(self)
Écriture : cfg.learning_rate = 0.01    ──► exécute @learning_rate.setter def learning_rate(self, value)
Suppression : del cfg.learning_rate    ──► exécute @learning_rate.deleter (rarement nécessaire)
```

### Les 3 usages clés de `@property`

1. **Validation d'invariants** (`@property` + `@nom.setter`) : rejeter immédiatement toute valeur invalide (ex. `learning_rate <= 0` ou `batch_size <= 0`) avec une `ValueError` explicite.
2. **Attribut calculé en lecture seule** (`@property` sans setter) : exposer une valeur dérivée toujours synchronisée (ex. `steps_per_epoch = ceil(_dataset_size / _batch_size)`). Si l'on tente de l'écraser, Python lève `AttributeError`.
3. **Évolution sans rupture d'API** : vous pouvez démarrer avec un simple attribut public `self.learning_rate`, puis le convertir plus tard en `@property` avec validation **sans modifier une seule ligne du code appelant**.

---

## 3. Pratique / Code

L'exemple suivant montre une classe `TrainingConfig` qui protège ses hyperparamètres dès `__init__`, expose une propriété calculée en lecture seule (`steps_per_epoch`) et illustre le *name mangling*.

Le fichier exécutable se trouve dans [`exercises/encapsulation_property_demo.py`](exercises/encapsulation_property_demo.py).

```python
"""Démonstration 3.30 : Encapsulation, conventions de visibilité et @property."""

from __future__ import annotations

import math


class TrainingConfig:
    """Configuration d'entraînement protégée par validation via @property."""

    def __init__(
        self,
        learning_rate: float,
        batch_size: int,
        dataset_size: int,
        api_secret: str = "dev-token",
    ) -> None:
        # Utilisation des setters dès __init__ pour garantir des invariants valides
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self._dataset_size = dataset_size  # Convention : attribut interne (_protégé)
        self.__api_secret = api_secret     # Name mangling (__privé)

    @property
    def learning_rate(self) -> float:
        """Taux d'apprentissage (strictement compris entre 0 et 1)."""
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value: float) -> None:
        if not (0.0 < value <= 1.0):
            raise ValueError(
                f"learning_rate invalide ({value}) : doit être dans ]0, 1]."
            )
        self._learning_rate = float(value)

    @property
    def batch_size(self) -> int:
        """Taille de mini-lot (entier strictement positif)."""
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(
                f"batch_size invalide ({value}) : doit être un entier > 0."
            )
        self._batch_size = value

    @property
    def steps_per_epoch(self) -> int:
        """Propriété calculée en lecture seule (aucun setter défini)."""
        return math.ceil(self._dataset_size / self._batch_size)

    def masked_secret(self) -> str:
        """Expose une version masquée de l'attribut avec name mangling."""
        return f"***{self.__api_secret[-4:]}"


if __name__ == "__main__":
    cfg = TrainingConfig(learning_rate=0.001, batch_size=32, dataset_size=1000)
    print(f"LR initial         : {cfg.learning_rate}")
    print(f"Batch size         : {cfg.batch_size}")
    print(f"Steps / epoch      : {cfg.steps_per_epoch}")
    print(f"Secret masqué      : {cfg.masked_secret()}")

    # Modification contrôlée via le setter
    cfg.batch_size = 64
    print(f"Nouveau batch size : {cfg.batch_size} -> Steps / epoch : {cfg.steps_per_epoch}")

    # Tentative d'affectation invalide bloquée par le setter
    try:
        cfg.learning_rate = -0.5
    except ValueError as err:
        print(f"Validation bloquée : {err}")

    # Tentative de modification d'une propriété en lecture seule
    try:
        cfg.steps_per_epoch = 10  # type: ignore[misc]
    except AttributeError as err:
        print(f"Lecture seule      : {err}")

    # Illustration du name mangling (ce n'est pas une vraie sécurité cryptographique)
    print("Accès direct __api_secret :", hasattr(cfg, "__api_secret"))
    print("Nom transformé (mangled)  :", hasattr(cfg, "_TrainingConfig__api_secret"))
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/30_encapsulation_and_property/exercises/encapsulation_property_demo.py"
```

Sortie vérifiée :

```text
LR initial         : 0.001
Batch size         : 32
Steps / epoch      : 32
Secret masqué      : ***oken
Nouveau batch size : 64 -> Steps / epoch : 16
Validation bloquée : learning_rate invalide (-0.5) : doit être dans ]0, 1].
Lecture seule      : property 'steps_per_epoch' of 'TrainingConfig' object has no setter
Accès direct __api_secret : False
Nom transformé (mangled)  : True
```

**Détail subtil à remarquer :** dans `batch_size.setter`, on teste `isinstance(value, bool)` parce qu'en Python `bool` hérite de `int` (`isinstance(True, int)` vaut `True` !). Un bon setter évite d'accepter `batch_size = True` comme s'il s'agissait de `1`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Récursion infinie dans un getter/setter** | Écrire `return self.learning_rate` dans `@property` ou `self.learning_rate = value` dans le setter rappelle la propriété en boucle (`RecursionError`). | Stocker la valeur réelle dans un attribut interne préfixé d'un underscore (`self._learning_rate`). |
| **Bypass du setter dans `__init__`** | Écrire `self._learning_rate = learning_rate` dans `__init__` contourne la validation lors de la construction. | Affecter `self.learning_rate = learning_rate` dans `__init__` pour réutiliser la validation du setter. |
| **Cacher un calcul très coûteux (I/O, réseau, boucle lourde) dans `@property`** | L'appelant pense lire un simple attribut instantané (`O(1)`), mais déclenche un traitement lent ou des effets de bord. | Réserver `@property` aux accès rapides et sans effet de bord ; utiliser une méthode explicite (`compute_metrics()`, `load_data()`) pour les opérations coûteuses. |
| **Abuser du double underscore `__attr`** | Rend le débogage, les tests unitaires et l'héritage inutilement pénibles sans offrir de sécurité réelle. | Utiliser `_attr` par défaut pour les attributs internes, et réserver `__attr` aux rares cas où l'on veut prévenir une collision de noms dans une hiérarchie de classes. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle différence existe-t-il entre `_attribut` et `__attribut` en Python ? Lequel utiliser en priorité pour un détail d'implémentation ?
2. Pourquoi la propriété `steps_per_epoch` dans `TrainingConfig` se met-elle automatiquement à jour lorsque `cfg.batch_size` passe de `32` à `64` ?
3. Pourquoi écrit-on `self.learning_rate = learning_rate` (sans underscore) dans `__init__` alors que le setter écrit `self._learning_rate = float(value)` (avec underscore) ?

### Mini-exercice pratique

Enrichis [`exercises/encapsulation_property_demo.py`](exercises/encapsulation_property_demo.py) en ajoutant à `TrainingConfig` :
1. Un attribut `dataset_size` exposé via `@property` et `@dataset_size.setter`, qui refuse tout entier `<= 0` (et les booléens).
2. Une propriété en lecture seule `total_samples_for_epochs` ou une méthode `total_steps(epochs: int) -> int` qui valide `epochs > 0` et renvoie `epochs * self.steps_per_epoch`.
3. Vérifie dans le bloc `if __name__ == "__main__":` qu'une valeur négative pour `dataset_size` lève bien une `ValueError`.

---

## 6. À retenir

- L'**encapsulation** protège la cohérence interne (les invariants) d'un objet et sépare son API publique de son implémentation interne.
- En Python, la visibilité est conventionnelle : `attr` (public), `_attr` (interne/protégé), `__attr` (*name mangling* pour éviter les collisions en héritage).
- `@property` permet d'ajouter validation, lecture seule ou calcul dynamique tout en gardant une syntaxe d'attribut naturelle (`obj.x`).
- Toujours stocker la donnée sous-jacente dans `_attr` à l'intérieur du getter/setter pour éviter la récursion infinie.
- Une `@property` doit rester rapide et sans effet de bord surprenant ; pour un calcul lourd, utiliser une méthode.

---

## Références

- Documentation officielle Python 3 — Fonction intégrée `property` : https://docs.python.org/3/library/functions.html#property
- Documentation officielle Python 3 — *Private Variables* (Tutorial 9.6) : https://docs.python.org/3/tutorial/classes.html#private-variables
- PEP 8 — *Designing for Inheritance* (conventions `_` et `__`) : https://peps.python.org/pep-0008/#designing-for-inheritance
- Luciano Ramalho, *Fluent Python* (2e éd., O'Reilly) — Chapitre 22 (*Dynamic Attributes and Properties*).
