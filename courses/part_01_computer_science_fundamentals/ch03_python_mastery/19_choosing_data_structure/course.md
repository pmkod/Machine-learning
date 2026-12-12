# 3.19. Choisir la bonne structure de données selon le problème

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3C : Structures de données
- **Point du sommaire** : `3.19. Choisir la bonne structure de données selon le problème` (`sources/table_of_contents.md`)

---

## 1. Intuition

Connaître la syntaxe de `list`, `tuple`, `dict` et `set` est une première étape ; savoir **laquelle choisir** face à un problème concret est ce qui distingue un code amateur d'un code d'ingénieur.

Choisir la mauvaise structure peut avoir deux conséquences majeures :
1. **Un impact catastrophique sur les performances** : chercher 1 000 identifiants dans une liste de 50 000 éléments peut prendre près d'une seconde, alors que la même recherche dans un `set` prend moins d'un dixième de milliseconde (plus de **10 000 fois plus rapide**).
2. **Une perte de clarté et de sûreté** : utiliser une `list` pour des ratios immuables ou des indices numériques au lieu de clés nommées favorise les bugs silencieux.

---

## 2. Explication structurée

### Tableau comparatif des 4 structures intégrées

| Critère | `list` | `tuple` | `dict` | `set` |
| :--- | :--- | :--- | :--- | :--- |
| **Ordonné ?** | Oui | Oui | Oui (ordre d'insertion, Python 3.7+) | Non |
| **Mutable ?** | Oui | Non | Oui | Oui (`frozenset` si immuable) |
| **Doublons autorisés ?** | Oui | Oui | Clés uniques / valeurs libres | Non (éléments uniques) |
| **Accès par index `x[i]`** | O(1) | O(1) | Non (accès par clé) | Non |
| **Recherche `x in c`** | **O(n)** (lent) | **O(n)** (lent) | **O(1)** moyen (sur les clés) | **O(1)** moyen |
| **Ajout en fin / insertion clé** | O(1) amorti (`append`) | Impossible | O(1) moyen | O(1) moyen (`add`) |
| **Usage typique** | Séquence évolutive | Enregistrement fixe, clé de `dict` | Association `clé -> valeur`, config, comptage | Unicité, tests d'appartenance rapides, algèbre ensembliste |

### Arbre de décision pratique

```text
De quoi ai-je besoin ?
├── Associer une clé à une valeur (accès par nom/ID, comptage, config)
│   └── dict
├── Garantir l'unicité, tester rapidement `x in ...`, comparer deux collections
│   └── set (ou frozenset si immuable / clé de dict)
└── Conserver une séquence ordonnée (doublons possibles, accès par position)
    ├── Doit être modifiée (ajout, tri, suppression) ──▶ list
    └── Enregistrement fixe / ne doit pas changer    ──▶ tuple
```

### Au-delà des 4 types de base (aperçu vers la suite du cours)

Les 4 structures intégrées couvrent la grande majorité des besoins quotidiens, mais Python fournit aussi dans sa bibliothèque standard (voir point `3.24`) des structures spécialisées quand un compromis précis devient critique :
- `collections.deque` : file FIFO rapide (O(1) aux deux extrémités, là où `list.pop(0)` est O(n)).
- `collections.Counter` et `collections.defaultdict` : variantes ergonomiques de `dict` pour le comptage et le regroupement.
- `NumPy ndarray` (Partie 3) : tableaux numériques contigus en mémoire, indispensables dès qu'on fait du calcul vectoriel ou matriciel en Machine Learning.

---

## 3. Pratique / Code

Le script exécutable [`exercises/benchmark_structures.py`](exercises/benchmark_structures.py) mesure concrètement l'écart de performance entre `list` (O(n)) et `set` (O(1)) sur une recherche d'appartenance, puis montre comment combiner les 4 structures dans une expérience ML.

```python
"""Comparaison de performance (list vs set) et choix de structure de données."""

import time


def benchmark_membership(n_items: int, targets: list[int]) -> tuple[float, float]:
    """Compare le temps de recherche d'appartenance dans une list vs un set."""
    data_list = list(range(n_items))
    data_set = set(data_list)

    start = time.perf_counter()
    list_hits = sum(1 for target in targets if target in data_list)
    list_time = time.perf_counter() - start

    start = time.perf_counter()
    set_hits = sum(1 for target in targets if target in data_set)
    set_time = time.perf_counter() - start

    assert list_hits == set_hits
    return list_time, set_time


def main() -> None:
    # 1. Benchmark : 1 000 recherches dans 50 000 identifiants
    n_items = 50_000
    queries = list(range(49_500, 50_500))  # 500 présents + 500 absents
    list_s, set_s = benchmark_membership(n_items, queries)

    print(f"Recherche de {len(queries)} clés dans {n_items} éléments :")
    print(f"  - list (O(n)) : {list_s * 1000:7.2f} ms")
    print(f"  - set  (O(1)) : {set_s * 1000:7.4f} ms")
    if set_s > 0:
        print(f"  - Accélération approximative : x{list_s / set_s:.0f}")

    # 2. Combiner les 4 structures pour le bon rôle dans un pipeline ML
    experiment = {
        "feature_names": ["age", "income", "tenure"],        # list : ordre + modifiable
        "split_ratios": (0.7, 0.15, 0.15),                   # tuple : fixe, immuable
        "hyperparams": {"lr": 0.01, "epochs": 20},           # dict : accès par clé
        "excluded_ids": {9001, 9002, 9005},                  # set : unicité + O(1)
    }
    print("\nStructure d'expérience bien typée :")
    for key, value in experiment.items():
        print(f"  - {key:<14} ({type(value).__name__:<5}) -> {value}")


if __name__ == "__main__":
    main()
```

Commande d'exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/19_choosing_data_structure/exercises/benchmark_structures.py"
```

Sortie vérifiée (les durées exactes varient légèrement selon la machine, l'ordre de grandeur reste identique) :

```text
Recherche de 1000 clés dans 50000 éléments :
  - list (O(n)) :  742.98 ms
  - set  (O(1)) :  0.0486 ms
  - Accélération approximative : x15285

Structure d'expérience bien typée :
  - feature_names  (list ) -> ['age', 'income', 'tenure']
  - split_ratios   (tuple) -> (0.7, 0.15, 0.15)
  - hyperparams    (dict ) -> {'lr': 0.01, 'epochs': 20}
  - excluded_ids   (set  ) -> {9001, 9002, 9005}
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Faire `if id in liste_ids:` dans une boucle sur des milliers de lignes** | Complexité globale O(n × m) : le script de prétraitement devient quadratique et « fige » quand le dataset grandit. | Convertir une fois en `set` (`ids_set = set(liste_ids)`) avant la boucle. |
| **Tout mettre dans des listes par habitude** | On perd les garanties d'immuabilité (`tuple`), d'unicité (`set`) et la lisibilité des champs nommés (`dict`). | Se poser systématiquement les 3 questions : *ordre ? mutabilité ? accès par clé ou unicité ?* |
| **Oublier le coût mémoire des `dict` et `set`** | Une table de hachage consomme davantage de RAM qu'une liste ou un tuple compact de même taille. | Pour des millions de valeurs numériques homogènes, passer à NumPy plutôt qu'à des structures Python pures. |
| **Optimiser prématurément sur 10 éléments** | Sur une liste de 5 éléments, `x in list` est négligeable et parfois même plus simple que construire un `set`. | Choisir d'abord la structure la plus fidèle au sens métier, et optimiser les recherches répétées sur de grands volumes. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle structure choisirais-tu pour chacun des cas suivants (justifie en une phrase) :
   - a) Stocker la liste noire de 200 000 identifiants utilisateurs à filtrer lors du chargement d'un dataset ;
   - b) Stocker l'historique des pertes (*losses*) d'entraînement époque par époque ;
   - c) Stocker les dimensions `(hauteur, largeur)` d'une image redimensionnée ;
   - d) Associer chaque nom de modèle à son score F1 sur le jeu de validation.
2. Pourquoi le benchmark montre-t-il un facteur d'accélération supérieur à 10 000 entre `list` et `set` sur 50 000 éléments ?
3. Dans quel cas vaut-il mieux utiliser `collections.deque` plutôt qu'une `list` ?

### Mini-exercice pratique

Modifie [`exercises/benchmark_structures.py`](exercises/benchmark_structures.py) pour ajouter une troisième mesure : la recherche d'appartenance dans un `dict` (`dict.fromkeys(data_list)`).
- Compare le temps obtenu avec celui du `set` et de la `list` pour `n_items = 50_000` puis `n_items = 100_000`, et observe comment évolue le temps de la `list` (linéaire) par rapport au `set` et au `dict` (quasi constant).

---

## 6. À retenir

- Le choix d'une structure de données repose sur **l'opération dominante** (accès par position, recherche par clé, test d'appartenance, modification) et sur les **invariants** souhaités (ordre, unicité, immuabilité).
- `list` : séquence ordonnée et modifiable ; accès par index O(1), mais recherche `in` en **O(n)**.
- `tuple` : séquence ordonnée et immuable ; protège les données fixes et peut servir de clé de dictionnaire.
- `dict` : association `clé -> valeur` en **O(1)** moyen, ordre d'insertion préservé.
- `set` : unicité garantie, test d'appartenance en **O(1)** moyen et opérations ensemblistes natives.
- En ingénierie ML, remplacer une recherche répétée dans une `list` par un `set` ou un `dict` transforme souvent un prétraitement lent en un pipeline quasi instantané.

---

## Références

- Documentation officielle Python — *Data Structures* : https://docs.python.org/3/tutorial/datastructures.html
- Python Wiki — *TimeComplexity* : https://wiki.python.org/moin/TimeComplexity
- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, MIT Press) — Partie III (« Data Structures »).
