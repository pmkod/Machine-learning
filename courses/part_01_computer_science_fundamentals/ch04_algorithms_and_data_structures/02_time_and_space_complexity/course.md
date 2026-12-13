# 4.2. Complexité temporelle et spatiale

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 4 — Algorithmique et structures de données
- **Point du sommaire** : `4.2. Complexité temporelle et spatiale` (`sources/table_of_contents.md`)

---

## 1. Intuition

Supposons que vous deviez vérifier si un fichier de 100 000 identifiants clients contient des doublons avant d'entraîner un modèle de Machine Learning.

- **Méthode 1** : prendre le premier identifiant et le comparer à tous les suivants, puis le deuxième à tous les suivants, etc. Vous n'utilisez quasiment aucune mémoire supplémentaire, mais vous faites des milliards de comparaisons.
- **Méthode 2** : enregistrer chaque identifiant déjà rencontré dans un ensemble basé sur une table de hachage (un `set` en Python). Pour chaque nouvel identifiant, le test d'appartenance s'effectue en temps moyen constant $O(1)$. C'est des milliers de fois plus rapide, mais vous devez conserver en mémoire vive (RAM) l'ensemble des identifiants déjà rencontrés.

C'est tout l'enjeu de l'analyse de complexité : mesurer comment un algorithme consomme deux ressources critiques lorsque la taille des données $n$ augmente :
1. Le **temps de calcul** (**complexité temporelle**).
2. La **mémoire vive (RAM / VRAM)** (**complexité spatiale**).

---

## 2. Explication structurée

### Pourquoi ne pas se contenter du chronomètre ?

Mesurer le temps en secondes (*wall-clock time*) dépend fortement du contexte : processeur, charge de la machine, langage, version de Python, taille du cache.

Pour comparer deux algorithmes de façon **indépendante de la machine**, on compte le **nombre d'opérations élémentaires** (comparaisons, affectations, accès mémoire) et la **quantité de mémoire auxiliaire** en fonction de la taille de l'entrée $n$.

### Complexité temporelle (*Time Complexity*)

Elle décrit comment le nombre d'opérations évolue en fonction de la taille de l'entrée $n$. On distingue trois scénarios :

| Scénario | Signification | Utilité en ingénierie |
| :--- | :--- | :--- |
| **Meilleur cas (*best case*)** | Entrée la plus favorable (ex. élément trouvé au premier indice). | Rarement utile seul : trop optimiste. |
| **Cas moyen (*average case*)** | Comportement attendu sur une distribution typique d'entrées. | Utile pour estimer les performances moyennes (ex. tables de hachage). |
| **Pire cas (*worst case*)** | Borne supérieure garantie, même sur l'entrée la plus défavorable. | **Référence principale** pour garantir la robustesse et la latence en production. |

### Complexité spatiale (*Space Complexity*)

Elle mesure la quantité de mémoire nécessaire à l'exécution en fonction de $n$. On distingue :
- **Espace total** : mémoire occupée par l'entrée elle-même + mémoire de travail.
- **Espace auxiliaire (*auxiliary space*)** : mémoire **supplémentaire** allouée par l'algorithme (variables temporaires, structures intermédiaires, pile d'appels récursifs). C'est généralement cette mesure qui intéresse l'ingénieur.

Exemple classique : un algorithme qui modifie un tableau **en place (*in-place*)** utilise un espace auxiliaire constant, alors qu'un algorithme qui crée une copie filtrée du tableau utilise un espace auxiliaire proportionnel à $n$.

### Le compromis temps / mémoire (*Time-Space Tradeoff*)

En informatique et en Machine Learning, **on échange très souvent de la mémoire contre du temps** (ou inversement) :

```text
Plus de mémoire auxiliaire (cache, index, précalculs)  <--->  Moins de temps de calcul
Moins de mémoire (recalcul à la volée, streaming)      <--->  Plus de temps de calcul
```

Exemples concrets en ML :
- **Mémoïsation / cache de features** : stocker en RAM des représentations déjà calculées (embeddings, statistiques) accélère l'entraînement ou l'inférence, mais augmente la consommation mémoire.
- **Gradient checkpointing** (Deep Learning) : lorsqu'un réseau de neurones ne tient pas en VRAM GPU, on choisit de ne pas conserver toutes les activations intermédiaires et de les **recalculer** pendant la rétropropagation — on économise de la mémoire au prix d'un surcoût en temps de calcul.
- **Mini-batchs** : au lieu de charger tout un dataset de 100 Go en RAM d'un coup, on traite des lots de taille fixe (espace auxiliaire borné).

---

## 3. Pratique / Code

Le script [`exercises/complexity_tradeoff_demo.py`](exercises/complexity_tradeoff_demo.py) compare deux algorithmes de détection de doublons dans le **pire cas** (aucun doublon dans la liste), en mesurant à la fois le temps d'exécution (`time.perf_counter`) et le pic de mémoire auxiliaire (`tracemalloc`).

```python
def has_duplicate_nested_loops(items: Sequence[int]) -> bool:
    """Détecte un doublon sans structure auxiliaire : temps O(n^2), espace O(1)."""
    n = len(items)
    for i in range(n):
        for j in range(i + 1, n):
            if items[i] == items[j]:
                return True
    return False


def has_duplicate_with_set(items: Sequence[int]) -> bool:
    """Détecte un doublon avec un ensemble : temps O(n), espace O(n)."""
    seen: set[int] = set()
    for item in items:
        if item in seen:
            return True
        seen.add(item)
    return False
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch04_algorithms_and_data_structures/02_time_and_space_complexity/exercises/complexity_tradeoff_demo.py"
```

Sortie réelle vérifiée (les durées exactes varient légèrement selon la machine, mais les ordres de grandeur restent identiques) :

```text
n= 500 | Double boucle :   14.15 ms, pic mémoire=  0 Ko | Set :  0.061 ms, pic mémoire= 40 Ko
n=2000 | Double boucle :   93.59 ms, pic mémoire=  0 Ko | Set :  0.198 ms, pic mémoire=160 Ko
n=4000 | Double boucle :  380.14 ms, pic mémoire=  0 Ko | Set :  0.266 ms, pic mémoire=160 Ko
```

**Ce que ces mesures montrent :**
- Quand $n$ double de `2000` à `4000`, la double boucle prend environ **4 fois plus de temps** (`93.59 ms` → `380.14 ms`), car le nombre de comparaisons croît comme $n^2$. En revanche, elle ne consomme quasiment **aucune mémoire auxiliaire** (`0 Ko`).
- Avec un `set`, le temps reste sous la milliseconde (`0.266 ms`, plus de **1 400 fois plus rapide**), au prix d'environ `160 Ko` de mémoire auxiliaire pour stocker l'ensemble `seen`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Ignorer la complexité spatiale** | Un algorithme rapide qui duplique un dataset de 20 Go en mémoire provoque un crash *Out Of Memory (OOM)*. | Estimer la mémoire maximale (pics d'allocation, copies intermédiaires) avant de lancer un pipeline sur de gros volumes. |
| **Oublier la pile d'appels récursifs** | Une fonction récursive de profondeur $n$ consomme une mémoire auxiliaire proportionnelle à $n$ sur la pile, même sans créer de liste. | Compter la profondeur de récursion dans la complexité spatiale (et préférer une version itérative si $n$ peut être grand). |
| **Benchmarker uniquement sur de petites entrées** | Sur $n = 100$, un algorithme lent peut sembler aussi rapide qu'un bon algorithme à cause des constantes d'initialisation. | Toujours tester la montée en charge (*scaling*) sur plusieurs ordres de grandeur ($n$, $2n$, $10n$). |
| **Sous-estimer les copies cachées en Python** | Des opérations anodines comme `data = data[1:]` ou `df.copy()` créent de nouvelles structures en mémoire à chaque appel. | Identifier les opérations qui allouent une nouvelle copie vs celles qui travaillent en place ou par vue (*view* / générateur). |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi privilégie-t-on généralement l'analyse du **pire cas** plutôt que du **meilleur cas** en ingénierie logicielle ?
2. Quelle est la différence entre l'**espace total** et l'**espace auxiliaire** d'un algorithme ?
3. Donne un exemple concret (en ML ou en développement) où il est pertinent d'accepter un temps de calcul plus long pour réduire la consommation mémoire.

### Mini-exercice pratique

Ajoute une troisième approche dans [`exercises/complexity_tradeoff_demo.py`](exercises/complexity_tradeoff_demo.py) : `has_duplicate_by_sorting(items)`.
- Trie une copie de la liste avec `sorted(items)`, puis vérifie en une seule passe si deux éléments consécutifs sont égaux.
- Compare son temps d'exécution et son pic mémoire avec les deux autres fonctions pour `n = 500`, `2000` et `4000`. Que constates-tu ?

---

## 6. À retenir

- La **complexité temporelle** mesure l'évolution du nombre d'opérations en fonction de la taille de l'entrée $n$, indépendamment du matériel.
- La **complexité spatiale** (en particulier l'**espace auxiliaire**) mesure la mémoire supplémentaire nécessaire à l'exécution, pile de récursion incluse.
- L'analyse du **pire cas** donne une garantie de robustesse indispensable en production.
- Le **compromis temps / mémoire** est omniprésent : on utilise souvent plus de mémoire (index, cache, `set`) pour gagner en vitesse, ou inversement (streaming, recalcul) sous contrainte RAM/VRAM.
- En pratique, on combine **analyse théorique** (ordre de grandeur) et **mesures réelles** (`time.perf_counter`, `tracemalloc`) sur plusieurs tailles d'entrée.

---

## Références

- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd.) — Chapitre 2 (« Analyzing Algorithms ») et Chapitre 3.
- Documentation officielle Python — module `tracemalloc` : https://docs.python.org/3/library/tracemalloc.html
- Documentation officielle Python — module `time` (`perf_counter`) : https://docs.python.org/3/library/time.html
