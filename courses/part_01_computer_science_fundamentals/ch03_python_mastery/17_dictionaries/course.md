# 3.17. Les dictionnaires : clés, valeurs, parcours et cas d'usage

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3C : Structures de données
- **Point du sommaire** : `3.17. Les dictionnaires : clés, valeurs, parcours et cas d'usage` (`sources/table_of_contents.md`)

---

## 1. Intuition

Avec une liste, on accède à une information par sa **position** (`scores[0]`, `scores[1]`). Mais dans la vraie vie — et en Machine Learning —, on cherche presque toujours une information par son **nom** ou son **identifiant** : quelle est la valeur du `learning_rate` ? Combien d'exemples appartiennent à la classe `"spam"` ? Quel est l'index numérique associé au mot `"bonjour"` dans un vocabulaire NLP ?

Un **dictionnaire** (`dict`) associe des **clés uniques** à des **valeurs** (`clé -> valeur`). En interne, Python utilise une **table de hachage** (*hash table*), ce qui permet de retrouver, d'ajouter ou de modifier une valeur par sa clé en temps quasi constant **O(1)** en moyenne, même si le dictionnaire contient un million d'entrées.

---

## 2. Explication structurée

### Création et règles sur les clés

Un dictionnaire s'écrit avec des accolades `{clé: valeur}` :

```python
vide = {}  # Attention : {} crée un dict vide (et PAS un set vide)
config = {"model": "xgboost", "lr": 0.05, "max_depth": 6}
```

Règles fondamentales :
- **Clés uniques** : si une clé est répétée, la dernière valeur écrase la précédente.
- **Clés hachables (immuables)** : `str`, `int`, `float`, `tuple` (d'éléments immuables) peuvent être des clés ; `list`, `dict` et `set` ne le peuvent pas (`TypeError: unhashable type`).
- **Valeurs libres** : n'importe quel objet Python (nombre, liste, autre dictionnaire, fonction, etc.).
- **Ordre d'insertion préservé** : garanti officiellement par le langage depuis **Python 3.7**.

### Lecture, modification, suppression et fusion

| Opération | Syntaxe | Comportement si la clé est absente |
| :--- | :--- | :--- |
| Accès direct | `d[cle]` | Lève `KeyError` |
| Accès sûr | `d.get(cle, defaut)` | Retourne `defaut` (`None` si omis) sans erreur |
| Ajout / mise à jour | `d[cle] = val` | Crée l'entrée ou écrase l'existante |
| Suppression avec retour | `d.pop(cle, defaut)` | Retourne `defaut` (ou lève `KeyError` si pas de défaut) |
| Suppression directe | `del d[cle]` | Lève `KeyError` |
| Test d'appartenance | `cle in d` | Vérifie la présence dans les **clés** en O(1) |
| Fusion (Python 3.9+) | `d3 = d1 \| d2` | Crée un nouveau `dict` (`d2` écrase les clés communes) |
| Mise à jour en place | `d1.update(d2)` ou `d1 \|= d2` | Modifie `d1` en place |

### Parcourir un dictionnaire

Trois vues dynamiques permettent de parcourir un dictionnaire sans copier inutilement les données :
- `for k in d:` (équivalent à `d.keys()`) : parcourt les **clés**.
- `for v in d.values():` : parcourt les **valeurs**.
- `for k, v in d.items():` : parcourt les **paires `(clé, valeur)`** (idéal avec l'unpacking).

### Cas d'usage incontournables en Machine Learning

1. **Hyperparamètres et configurations** : sérialisables directement en JSON (`{"lr": 0.01, "epochs": 50}`).
2. **Comptage de fréquences** : distribution des classes d'un dataset, occurrences de mots (*bag of words*).
3. **Encodage / tables de correspondance (*mapping*)** : convertir des étiquettes textuelles en entiers (`{"ham": 0, "spam": 1}`) ou un vocabulaire NLP (`token_to_id`).
4. **Regroupement (*grouping*)** : associer chaque utilisateur ou catégorie à sa liste d'événements.

---

## 3. Pratique / Code

Le script exécutable se trouve dans [`exercises/dictionaries_usage.py`](exercises/dictionaries_usage.py).

```python
"""Démonstration des dictionnaires Python : accès sûr, parcours et comptage."""


def count_labels(labels: list[str]) -> dict[str, int]:
    """Compte la fréquence de chaque classe dans un jeu de données."""
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts


def main() -> None:
    # 1. Configuration d'un entraînement ML sous forme de dictionnaire
    model_config = {
        "model": "gradient_boosting",
        "learning_rate": 0.05,
        "max_depth": 6,
    }

    # Accès sûr avec .get() (évite KeyError si la clé est absente)
    lr = model_config.get("learning_rate")
    seed = model_config.get("random_seed", 42)
    print(f"learning_rate={lr}, random_seed (défaut)={seed}")

    # 2. Fusion de configurations avec l'opérateur | (Python 3.9+)
    overrides = {"learning_rate": 0.01, "random_seed": 123}
    effective_config = model_config | overrides
    print("Configuration fusionnée :", effective_config)

    # 3. Parcours des paires clé/valeur avec .items()
    print("Paramètres actifs :")
    for key, value in effective_config.items():
        print(f"  - {key}: {value}")

    # 4. Cas d'usage classique : distribution des classes d'un dataset
    dataset_labels = ["spam", "ham", "ham", "spam", "ham", "ham", "phishing"]
    distribution = count_labels(dataset_labels)
    print("Distribution des classes :", distribution)


if __name__ == "__main__":
    main()
```

Commande d'exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/17_dictionaries/exercises/dictionaries_usage.py"
```

Sortie vérifiée :

```text
learning_rate=0.05, random_seed (défaut)=42
Configuration fusionnée : {'model': 'gradient_boosting', 'learning_rate': 0.01, 'max_depth': 6, 'random_seed': 123}
Paramètres actifs :
  - model: gradient_boosting
  - learning_rate: 0.01
  - max_depth: 6
  - random_seed: 123
Distribution des classes : {'spam': 2, 'ham': 4, 'phishing': 1}
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Accéder par `d[cle]` sur des données externes incertaines** | Si une clé manque (ex. champ absent d'un JSON), le programme plante sur `KeyError`. | Utiliser `d.get(cle, valeur_par_defaut)` quand la clé est optionnelle ; garder `d[cle]` quand son absence est une vraie erreur à détecter tôt. |
| **Ajouter ou supprimer des clés pendant un `for k in d:`** | Python lève `RuntimeError: dictionary changed size during iteration`. | Itérer sur `list(d.keys())` ou construire un nouveau dictionnaire. |
| **Écrire `if cle in d.keys():`** | Verbeux et inutile : `in d` cherche déjà dans les clés en O(1). | Écrire directement `if cle in d:`. |
| **Masquer un bug avec `.get()` partout** | Si une clé critique est mal orthographiée (`cfg.get("lerning_rate", 0.01)`), l'erreur passe inaperçue. | Réserver `.get()` aux clés réellement optionnelles et valider les configurations obligatoires. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi une `list` ne peut-elle pas être utilisée comme clé d'un dictionnaire, alors qu'un `tuple` d'entiers le peut ?
2. Quelle différence existe-t-il entre `d["epochs"]` et `d.get("epochs", 10)` si la clé `"epochs"` est absente ?
3. Comment fusionner deux dictionnaires `defaults` et `user_args` sans modifier `defaults` en place ?

### Mini-exercice pratique

En t'appuyant sur [`exercises/dictionaries_usage.py`](exercises/dictionaries_usage.py), écris une fonction `invert_mapping(label_to_id: dict[str, int]) -> dict[int, str]` qui inverse un dictionnaire d'encodage (ex. `{"ham": 0, "spam": 1}` -> `{0: "ham", 1: "spam"}`).
- Que se passerait-il si deux clés initiales avaient la même valeur ? Ajoute une vérification (`if len(inverted) != len(label_to_id): raise ValueError(...)`).

---

## 6. À retenir

- Un **dictionnaire (`dict`)** associe des **clés uniques et hachables** à des valeurs arbitraires, avec un accès moyen en **O(1)**.
- L'ordre d'insertion des clés est garanti depuis Python 3.7.
- Utilisez `.get(cle, defaut)` pour les lectures optionnelles et `cle in d` pour tester la présence d'une clé.
- Parcourez proprement les paires avec `for cle, valeur in d.items():` et fusionnez deux dictionnaires avec `d1 | d2`.
- Les dictionnaires sont la colonne vertébrale des configurations ML, des comptages de fréquences et des tables de correspondance (*mappings*).

---

## Références

- Documentation officielle Python — *Data Structures: Dictionaries* : https://docs.python.org/3/tutorial/datastructures.html#dictionaries
- Documentation officielle Python — *Built-in Types: Mapping Types — `dict`* : https://docs.python.org/3/library/stdtypes.html#mapping-types-dict
- PEP 584 — *Add Union Operators To `dict`* (`|` et `|=`) : https://peps.python.org/pep-584/
