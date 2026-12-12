# 3.29. Introduction à la POO : intuition, classes, objets, attributs et méthodes (`__init__`, `self`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3F : POO
- **Point du sommaire** : `3.29. Introduction à la POO : intuition, classes, objets, attributs et méthodes (__init__, self)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Lorsque l'on débute en Python, on écrit surtout des fonctions qui manipulent des listes et des dictionnaires. Cela fonctionne très bien pour un petit script. Mais dès qu'un programme gère des entités qui possèdent à la fois **un état qui évolue dans le temps** et **des opérations liées à cet état**, le code purement procédural devient vite fragile.

Prenons un exemple concret de Machine Learning : la standardisation d'une variable (`StandardScaler`).
- Sur les données d'entraînement (*train*), on calcule une moyenne `mean` et un écart-type `std`.
- Sur les données de validation et de test, on doit **réutiliser exactement cette moyenne et cet écart-type** (jamais ceux du test, pour éviter la fuite de données).
- Si l'on a 20 variables différentes, gérer 40 variables globales ou un dictionnaire rempli de clés manuelles (`stats["age_mean"]`, `stats["age_std"]`...) mène vite à des oublis ou à des mélanges.

La **programmation orientée objet (POO)** résout ce problème en regroupant au même endroit :
1. Les **données** propres à une entité (ses **attributs**).
2. Les **comportements** qui manipulent ces données (ses **méthodes**).

Une **classe** est le plan de construction (le moule) ; un **objet** (ou **instance**) est un exemplaire concret fabriqué à partir de ce plan, avec son propre état indépendant en mémoire.

---

## 2. Explication structurée

### Vocabulaire fondamental de la POO en Python

| Notion | Définition simple | Analogie | Exemple en ML (`scikit-learn` / PyTorch) |
| :--- | :--- | :--- | :--- |
| **Classe** (`class`) | Modèle abstrait décrivant la structure et le comportement d'un type d'objet. | Un plan d'architecte. | `StandardScaler`, `LinearRegression`, `nn.Linear` |
| **Objet / Instance** | Exemplaire concret créé à partir d'une classe (`age_scaler = StandardScaler("age")`). | Une maison construite d'après le plan. | `scaler = StandardScaler()` |
| **Attribut d'instance** | Variable stockée sur un objet précis (`self.mean_`). Indépendante d'une instance à l'autre. | La couleur des murs d'une maison donnée. | `model.coef_`, `scaler.mean_` |
| **Attribut de classe** | Variable définie directement dans le corps de la classe, partagée par toutes les instances. | Une norme de construction commune à toutes les maisons. | `StandardScaler.DEFAULT_EPS` |
| **Méthode** | Fonction définie à l'intérieur d'une classe et destinée à agir sur une instance. | Les actions possibles (ouvrir la porte, chauffer). | `scaler.fit(X)`, `model.predict(X)` |

### Le rôle de `__init__` et de `self`

```text
Appel :  age_scaler = StandardScaler("age")
                         │
                         ▼
1. Python crée un nouvel objet vide en mémoire.
2. Python appelle automatiquement StandardScaler.__init__(self=age_scaler, feature_name="age").
3. Les attributs (self.feature_name, self.mean_, ...) sont attachés à CET objet précis.
```

- **`__init__`** est l'**initialiseur** de la classe (souvent appelé à tort « constructeur » ; en Python, la création brute de l'objet est faite par `__new__`, puis `__init__` l'initialise). Il garantit que tout nouvel objet démarre dans un état cohérent et complet.
- **`self`** désigne **l'instance courante** sur laquelle la méthode est appelée. Ce n'est pas un mot-clé réservé du langage, mais une convention universelle de la communauté Python (PEP 8) qu'il faut toujours respecter.
- Quand on écrit `age_scaler.fit(age_train)`, Python traduit automatiquement cet appel en `StandardScaler.fit(age_scaler, age_train)` : l'objet `age_scaler` est passé en premier argument (`self`).

### Attributs d'instance vs attributs de classe

- Un **attribut d'instance** est défini dans `__init__` (ou une méthode) via `self.nom = valeur`. Chaque instance possède son propre espace de noms (`obj.__dict__`).
- Un **attribut de classe** est défini directement dans le bloc `class`. Il convient aux constantes ou valeurs par défaut **immuables** (un nombre, une chaîne, un tuple).
- **Attention** : si l'on réaffecte `self.DEFAULT_EPS = 1e-6` sur une instance, cela crée un attribut d'instance qui masque l'attribut de classe uniquement pour cet objet, sans modifier celui des autres instances.

### Conventions de nommage (PEP 8 et écosystème ML)

- **Noms de classes** : `CapWords` / `PascalCase` (ex. `StandardScaler`, `DataLoader`).
- **Noms de méthodes et d'attributs** : `snake_case` (ex. `fit_transform`, `feature_name`).
- **Suffixe `_` en ML (`scikit-learn`)** : par convention, les attributs **appris lors de `fit()`** se terminent par un tiret bas final (`mean_`, `std_`, `coef_`), ce qui les distingue immédiatement des hyperparamètres fournis à `__init__`.

---

## 3. Pratique / Code

Voici une implémentation minimale d'un `StandardScaler` qui illustre la création d'une classe, d'attributs de classe et d'instance, de `__init__`, de `self` et de l'indépendance entre deux objets.

Le fichier exécutable se trouve dans [`exercises/oop_intro_demo.py`](exercises/oop_intro_demo.py).

```python
"""Démonstration 3.29 : Classes, objets, attributs et méthodes (__init__, self)."""

from __future__ import annotations

import math


class StandardScaler:
    """Normalise une variable numérique (moyenne = 0, écart-type = 1).

    Inspiré de l'interface fit/transform de scikit-learn.
    """

    # Attribut de classe partagé par toutes les instances
    DEFAULT_EPS: float = 1e-8

    def __init__(self, feature_name: str) -> None:
        # Attributs d'instance propres à chaque objet créé
        self.feature_name: str = feature_name
        self.mean_: float | None = None
        self.std_: float | None = None
        self.is_fitted: bool = False

    def fit(self, values: list[float]) -> StandardScaler:
        """Calcule la moyenne et l'écart-type sur les données d'entraînement."""
        if not values:
            raise ValueError("Impossible d'ajuster le scaler sur une liste vide.")

        n = len(values)
        self.mean_ = sum(values) / n
        variance = sum((x - self.mean_) ** 2 for x in values) / n
        self.std_ = math.sqrt(variance)
        self.is_fitted = True
        return self

    def transform(self, values: list[float]) -> list[float]:
        """Applique la standardisation avec les paramètres appris dans fit()."""
        if not self.is_fitted or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Le scaler doit être ajusté avec fit() avant transform().")

        denom = self.std_ if self.std_ > self.DEFAULT_EPS else 1.0
        return [round((x - self.mean_) / denom, 3) for x in values]

    def summary(self) -> str:
        """Retourne un résumé lisible de l'état interne de l'objet."""
        if not self.is_fitted:
            return f"StandardScaler('{self.feature_name}') [non ajusté]"
        return (
            f"StandardScaler('{self.feature_name}') "
            f"[mean_={self.mean_:.2f}, std_={self.std_:.2f}]"
        )


if __name__ == "__main__":
    # Deux instances indépendantes de la même classe
    age_scaler = StandardScaler("age")
    salary_scaler = StandardScaler("salary_k")

    print("Avant fit :", age_scaler.summary())

    age_train = [20.0, 30.0, 40.0, 50.0]
    salary_train = [35.0, 45.0, 55.0, 65.0]

    age_scaler.fit(age_train)
    salary_scaler.fit(salary_train)

    print("Après fit :", age_scaler.summary())
    print("Après fit :", salary_scaler.summary())

    # Transformation de nouvelles données (validation/test) avec les stats du train
    print("Age normalisé (test)    :", age_scaler.transform([25.0, 35.0, 55.0]))
    print("Salaire normalisé (test):", salary_scaler.transform([40.0, 50.0, 70.0]))
    print("Même objet en mémoire ? :", age_scaler is salary_scaler)
    print("Attribut de classe EPS  :", StandardScaler.DEFAULT_EPS)
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/29_oop_intro/exercises/oop_intro_demo.py"
```

Sortie vérifiée :

```text
Avant fit : StandardScaler('age') [non ajusté]
Après fit : StandardScaler('age') [mean_=35.00, std_=11.18]
Après fit : StandardScaler('salary_k') [mean_=50.00, std_=11.18]
Age normalisé (test)    : [-0.894, 0.0, 1.789]
Salaire normalisé (test): [-0.894, 0.0, 1.789]
Même objet en mémoire ? : False
Attribut de classe EPS  : 1e-08
```

**Ce que cet exemple montre :**
- `age_scaler` et `salary_scaler` partagent le même code (la classe `StandardScaler`), mais chacun mémorise ses propres paramètres (`mean_=35.00` vs `mean_=50.00`).
- Le retour `return self` dans `fit()` permet le chaînage d'appels (`StandardScaler("age").fit(train).transform(test)`), un idiome standard dans `scikit-learn`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier `self` dans la signature d'une méthode** | L'appel `obj.methode()` lève `TypeError` car Python passe automatiquement l'instance en premier argument. | Toujours déclarer `self` en premier paramètre des méthodes d'instance. |
| **Mettre un objet mutable (`list`, `dict`) comme attribut de classe** | Toutes les instances partagent la **même** liste en mémoire : modifier l'une corrompt toutes les autres. | Initialiser les attributs mutables dans `__init__` (`self.history = []`). |
| **Créer des attributs dynamiquement hors de `__init__`** | L'objet change de structure selon l'ordre d'appel des méthodes ; le code devient imprévisible et difficile à typer. | Déclarer tous les attributs d'instance dans `__init__` (quitte à les initialiser à `None`). |
| **Mettre une classe partout (« OOP fever »)** | Une classe avec uniquement `__init__` et une seule méthode sans état est souvent moins claire qu'une simple fonction. | Utiliser une classe quand il y a un **état persistant** ou plusieurs comportements cohérents ; sinon, préférer une fonction. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence concrète entre une **classe** et une **instance**, et pourquoi `age_scaler is salary_scaler` renvoie-t-il `False` ?
2. Que se passerait-il si l'on écrivait `history = []` directement dans le corps de `StandardScaler` au lieu de `self.history = []` dans `__init__` ?
3. Pourquoi `StandardScaler.transform()` vérifie-t-il `self.is_fitted` avant de calculer la normalisation ?

### Mini-exercice pratique

Complète [`exercises/oop_intro_demo.py`](exercises/oop_intro_demo.py) en ajoutant deux méthodes à `StandardScaler` :
1. `fit_transform(self, values: list[float]) -> list[float]` qui appelle `self.fit(values)` puis renvoie `self.transform(values)`.
2. `inverse_transform(self, scaled_values: list[float]) -> list[float]` qui reconstruit les valeurs d'origine à partir des valeurs standardisées (`x = z * std_ + mean_`), en levant une `RuntimeError` si le scaler n'est pas encore ajusté.

Teste ensuite que `inverse_transform(age_scaler.transform([25.0, 35.0, 55.0]))` retrouve les valeurs initiales (à l'arrondi près).

---

## 6. À retenir

- La **POO** regroupe les données (**attributs**) et les opérations associées (**méthodes**) au sein d'une même entité cohérente.
- Une **classe** est le plan ; chaque appel `MaClasse(...)` crée une **instance** indépendante en mémoire.
- `__init__` initialise l'état de départ de l'instance et doit déclarer l'ensemble de ses attributs.
- `self` représente l'instance courante sur laquelle une méthode est invoquée.
- Les attributs **d'instance** appartiennent à un objet précis ; les attributs **de classe** sont partagés (à réserver aux constantes immuables).
- En Python, les classes sont un outil de structuration précieux pour les composants à état (scalers, modèles, datasets), mais une simple fonction reste préférable lorsqu'aucun état n'est nécessaire.

---

## Références

- Documentation officielle Python 3 — *Classes* (Tutorial, chapitre 9) : https://docs.python.org/3/tutorial/classes.html
- PEP 8 — *Style Guide for Python Code* (conventions de nommage des classes, méthodes et `self`) : https://peps.python.org/pep-0008/
- Luciano Ramalho, *Fluent Python* (2e éd., O'Reilly) — Chapitre 11 (*A Pythonic Object*).
