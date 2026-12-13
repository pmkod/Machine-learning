# 3.31. Héritage, composition et polymorphisme

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3F : POO
- **Point du sommaire** : `3.31. Héritage, composition et polymorphisme` (`sources/table_of_contents.md`)

---

## 1. Intuition

Quand un projet grandit, plusieurs classes se ressemblent ou doivent collaborer. Par exemple, dans un pipeline de Machine Learning, vous avez besoin de plusieurs étapes de prétraitement : un `MeanImputer` (remplacer les valeurs manquantes), un `ClipOutliers` (borner les valeurs extrêmes) et un `MinMaxScaler` (normaliser dans `[0, 1]`).

Trois questions d'architecture se posent immédiatement :
1. **Comment partager un contrat commun ou du code commun entre plusieurs variantes d'une même famille ?** → C'est l'**héritage** (*est-un* / *is-a*).
2. **Comment assembler plusieurs composants indépendants pour construire un objet plus complexe (un pipeline, un modèle avec un optimiseur) ?** → C'est la **composition** (*a-un* / *has-a*).
3. **Comment écrire du code qui pilote toutes ces étapes de façon uniforme sans enchaîner des `if isinstance(step, ...)` ?** → C'est le **polymorphisme**.

Comprendre quand choisir la **composition** plutôt que l'**héritage** est l'un des marqueurs clés d'un bon ingénieur logiciel et ML.

---

## 2. Explication structurée

### Héritage (*est-un* / *is-a*) et `super()`

Une classe enfant (sous-classe) hérite des attributs et méthodes d'une classe parente (classe de base). Elle peut :
- **réutiliser** une méthode du parent telle quelle (ex. `fit_transform()` défini une seule fois dans `BaseTransform`) ;
- **spécialiser / redéfinir** (*override*) une méthode (ex. `fit()` et `transform()`) ;
- **étendre** le comportement du parent en l'appelant proprement via `super().__init__(...)`.

En Python, le module standard `abc` (`ABC`, `@abstractmethod`) permet de définir une **classe de base abstraite** : on ne peut pas l'instancier directement, et toute sous-classe est obligée d'implémenter les méthodes abstraites pour respecter le contrat.

### Composition (*a-un* / *has-a*)

Au lieu de faire hériter `PreprocessingPipeline` de `MeanImputer` et de `MinMaxScaler` (ce qui serait absurde et rigide), le pipeline **contient** une liste d'étapes (`self.steps`).

```text
Héritage (est-un)                        Composition (a-un)
─────────────────                        ──────────────────
      BaseTransform                      PreprocessingPipeline
       ▲         ▲                               │ possède (self.steps)
       │         │                               ├──► MeanImputer
 MeanImputer  MinMaxScaler                       ├──► ClipOutliers
                                                 └──► MinMaxScaler
```

| Critère | Héritage (*is-a*) | Composition (*has-a*) |
| :--- | :--- | :--- |
| **Relation sémantique** | « `MeanImputer` **est un** `BaseTransform` ». | « `PreprocessingPipeline` **contient** des transformateurs ». |
| **Couplage** | Fort : modifier le parent peut casser les sous-classes. | Faible : chaque composant est indépendant et testable isolément. |
| **Flexibilité à l'exécution** | Fixée à la définition de la classe. | Dynamique : on peut réordonner, ajouter ou remplacer des composants à la volée. |
| **Cas d'usage en ML** | `nn.Module` (PyTorch), `BaseEstimator` (scikit-learn), hiérarchies peu profondes. | `sklearn.pipeline.Pipeline`, un `Trainer` contenant un modèle + un optimiseur + un logger. |

Règle d'or de conception logicielle (*Gang of Four*) : **« Favor object composition over class inheritance »** (privilégier la composition à l'héritage dès qu'il ne s'agit pas d'une véritable relation de spécialisation).

### Polymorphisme et *duck typing*

Le **polymorphisme** signifie qu'un même appel (`step.transform(data)`) peut déclencher des comportements différents selon l'objet concret reçu.

En Python, le polymorphisme fonctionne de deux manières complémentaires :
1. **Par héritage** : `MeanImputer` et `MinMaxScaler` héritent tous deux de `BaseTransform`.
2. **Par *duck typing*** (typage structurel implicite : un objet est compatible dès qu'il expose les méthodes et attributs attendus, indépendamment de sa hiérarchie de classes) : dans l'exemple ci-dessous, `ClipOutliers` **n'hérite pas** de `BaseTransform`, mais comme il possède `fit()` et `transform()`, `PreprocessingPipeline` l'accepte sans aucune modification. (Pour le typage statique moderne, on peut formaliser ce contrat avec `typing.Protocol`.)

---

## 3. Pratique / Code

L'exemple suivant combine une classe abstraite (`BaseTransform`), deux sous-classes (`MeanImputer`, `MinMaxScaler`), une classe indépendante compatible par *duck typing* (`ClipOutliers`) et un `PreprocessingPipeline` construit par **composition**.

Le fichier exécutable se trouve dans [`exercises/inheritance_composition_demo.py`](exercises/inheritance_composition_demo.py).

```python
"""Démonstration 3.31 : Héritage, composition et polymorphisme."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseTransform(ABC):
    """Classe de base abstraite définissant le contrat d'un transformateur."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def fit(self, values: list[float | None]) -> BaseTransform:
        """Apprend les paramètres sur le jeu d'entraînement."""

    @abstractmethod
    def transform(self, values: list[float | None]) -> list[float]:
        """Transforme une liste de valeurs."""

    def fit_transform(self, values: list[float | None]) -> list[float]:
        """Méthode concrète réutilisée par toutes les sous-classes."""
        self.fit(values)
        return self.transform(values)


class MeanImputer(BaseTransform):
    """Remplace les valeurs manquantes (None) par la moyenne du train."""

    def __init__(self) -> None:
        super().__init__(name="mean_imputer")
        self.fill_value_: float = 0.0

    def fit(self, values: list[float | None]) -> MeanImputer:
        valid = [v for v in values if v is not None]
        if not valid:
            raise ValueError("Aucune valeur non nulle pour calculer la moyenne.")
        self.fill_value_ = sum(valid) / len(valid)
        return self

    def transform(self, values: list[float | None]) -> list[float]:
        return [self.fill_value_ if v is None else float(v) for v in values]


class MinMaxScaler(BaseTransform):
    """Ramène les valeurs numériques dans l'intervalle [0, 1]."""

    def __init__(self) -> None:
        super().__init__(name="minmax_scaler")
        self.min_: float = 0.0
        self.max_: float = 1.0

    def fit(self, values: list[float | None]) -> MinMaxScaler:
        valid = [float(v) for v in values if v is not None]
        self.min_ = min(valid)
        self.max_ = max(valid)
        return self

    def transform(self, values: list[float | None]) -> list[float]:
        span = self.max_ - self.min_ or 1.0
        return [round((float(v) - self.min_) / span, 3) for v in values if v is not None]


class ClipOutliers:
    """Classe indépendante (sans hériter de BaseTransform) : duck typing."""

    def __init__(self, max_value: float) -> None:
        self.name = "clip_outliers"
        self.max_value = max_value

    def fit(self, values: list[float | None]) -> ClipOutliers:
        return self

    def transform(self, values: list[float | None]) -> list[float]:
        return [min(float(v), self.max_value) for v in values if v is not None]


class PreprocessingPipeline:
    """Composition : le pipeline *possède* des étapes au lieu d'en hériter."""

    def __init__(self, steps: list[object]) -> None:
        self.steps = steps

    def fit_transform(self, values: list[float | None]) -> list[float]:
        current: list[float | None] = list(values)
        for step in self.steps:
            # Polymorphisme : on appelle fit() et transform() sans tester le type
            step.fit(current)  # type: ignore[attr-defined]
            current = step.transform(current)  # type: ignore[attr-defined]
        return [float(v) for v in current if v is not None]

    def transform(self, values: list[float | None]) -> list[float]:
        current: list[float | None] = list(values)
        for step in self.steps:
            current = step.transform(current)  # type: ignore[attr-defined]
        return [float(v) for v in current if v is not None]


if __name__ == "__main__":
    train_data: list[float | None] = [10.0, None, 20.0, 30.0, 200.0]
    test_data: list[float | None] = [None, 15.0, 80.0]

    pipeline = PreprocessingPipeline(
        steps=[
            MeanImputer(),
            ClipOutliers(max_value=50.0),  # Fonctionne par polymorphisme (duck typing)
            MinMaxScaler(),
        ]
    )

    train_out = pipeline.fit_transform(train_data)
    test_out = pipeline.transform(test_data)

    print("Étapes du pipeline :", [getattr(s, "name") for s in pipeline.steps])
    print("Entrée train       :", train_data)
    print("Sortie train       :", train_out)
    print("Entrée test        :", test_data)
    print("Sortie test        :", test_out)
    print("MeanImputer est un BaseTransform :", isinstance(pipeline.steps[0], BaseTransform))
    print("ClipOutliers est un BaseTransform:", isinstance(pipeline.steps[1], BaseTransform))
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/31_inheritance_composition_polymorphism/exercises/inheritance_composition_demo.py"
```

Sortie vérifiée :

```text
Étapes du pipeline : ['mean_imputer', 'clip_outliers', 'minmax_scaler']
Entrée train       : [10.0, None, 20.0, 30.0, 200.0]
Sortie train       : [0.0, 1.0, 0.25, 0.5, 1.0]
Entrée test        : [None, 15.0, 80.0]
Sortie test        : [1.0, 0.125, 1.0]
MeanImputer est un BaseTransform : True
ClipOutliers est un BaseTransform: False
```

**Observation ML intéressante :** sur `train_data`, la moyenne calculée par `MeanImputer` avant clipping vaut `(10 + 20 + 30 + 200) / 4 = 65.0`, tirée vers le haut par la valeur aberrante `200.0`, puis plafonnée à `50.0` (soit `1.0` après `MinMaxScaler`). L'ordre des étapes dans un pipeline a donc un impact direct sur les données produites !

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Hiérarchies d'héritage profondes (4–5 niveaux)** | Le flux d'exécution devient difficile à suivre et chaque changement en haut de l'arbre crée des effets de bord imprévus. | Limiter l'héritage à 1 ou 2 niveaux ; privilégier la **composition** pour combiner des comportements. |
| **Oublier `super().__init__(...)` dans une sous-classe** | Les attributs initialisés par la classe parente n'existent pas, ce qui provoque des `AttributeError` plus tard. | Appeler `super().__init__(...)` dès qu'on surcharge `__init__`. |
| **Multiplier les `if isinstance(x, ...)`** | Casse le polymorphisme : à chaque nouvelle classe ajoutée, il faut modifier toutes les fonctions existantes. | S'appuyer sur une interface commune (`fit`/`transform`) et laisser chaque objet implémenter son propre comportement. |
| **Violer le principe de substitution de Liskov (LSP)** | Si une sous-classe modifie la signature ou le comportement attendu d'une méthode du parent, elle casse le code polymorphe qui l'utilise. | S'assurer qu'une sous-classe peut toujours remplacer sa classe parente sans surprise. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre une relation « *est-un* » et une relation « *a-un* » ? Donne un exemple concret de chacune dans un projet ML.
2. Pourquoi `ClipOutliers` fonctionne-t-il dans `PreprocessingPipeline` alors que `isinstance(ClipOutliers(50.0), BaseTransform)` renvoie `False` ?
3. Que se passe-t-il si l'on tente d'instancier directement `BaseTransform("test")` ? Pourquoi est-ce utile ?

### Mini-exercice pratique

Dans [`exercises/inheritance_composition_demo.py`](exercises/inheritance_composition_demo.py) :
1. Ajoute une nouvelle classe `ConstantOffset(BaseTransform)` qui ajoute une constante `offset: float` à chaque valeur dans `transform()` (et ne fait rien de spécial dans `fit()`, à part retourner `self`).
2. Insère `ConstantOffset(offset=5.0)` dans le pipeline et vérifie que le code de `PreprocessingPipeline` n'a besoin d'aucune modification.
3. Bonus ML : adapte `ClipOutliers` pour qu'il ignore `None` sans planter, place-le **avant** `MeanImputer` dans le pipeline, et observe comment la sortie sur `None` change.

---

## 6. À retenir

- L'**héritage** (*est-un*) factorise un contrat ou un comportement commun entre classes d'une même famille ; `super()` délègue proprement à la classe parente.
- Les classes abstraites (`abc.ABC`, `@abstractmethod`) rendent explicite le contrat qu'une sous-classe doit implémenter.
- La **composition** (*a-un*) assemble des objets indépendants ; elle est plus flexible, plus testable et à privilégier face à des hiérarchies d'héritage complexes.
- Le **polymorphisme** permet de traiter des objets de classes différentes via une interface commune, sans branchements conditionnels sur les types.
- En Python, le polymorphisme fonctionne aussi par ***duck typing*** : ce sont les méthodes disponibles qui comptent, pas uniquement l'arbre d'héritage.

---

## Références

- Documentation officielle Python 3 — *Inheritance* (Tutorial 9.5) : https://docs.python.org/3/tutorial/classes.html#inheritance
- Documentation officielle Python 3 — Module `abc` (*Abstract Base Classes*) : https://docs.python.org/3/library/abc.html
- Erich Gamma, Richard Helm, Ralph Johnson & John Vlissides, *Design Patterns: Elements of Reusable Object-Oriented Software* (Addison-Wesley, 1994) — Chapitre 1 (« Favor object composition over class inheritance »).
- Luciano Ramalho, *Fluent Python* (2e éd., O'Reilly) — Chapitre 13 (*Interfaces, Protocols, and ABCs*) et Chapitre 14 (*Inheritance: For Better or for Worse*).
