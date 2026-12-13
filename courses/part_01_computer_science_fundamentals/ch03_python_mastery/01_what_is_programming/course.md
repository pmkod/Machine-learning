# 3.1. Qu'est-ce que programmer ? Algorithme, code source et interpréteur Python

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3A : Premiers pas
- **Point du sommaire** : `3.1. Qu'est-ce que programmer ? Algorithme, code source et interpréteur Python` (`sources/table_of_contents.md`)

---

## 1. Intuition

Un ordinateur est une machine extrêmement rapide, mais totalement dépourvue d'initiative : il ne comprend ni les sous-entendus ni le français courant. **Programmer**, c'est formuler la résolution d'un problème en une suite d'instructions précises, non ambiguës et exécutables par une machine.

Pour bien démarrer, il est utile de distinguer trois réalités souvent confondues :
- L'**algorithme** est la procédure logique étape par étape permettant de résoudre un problème, indépendamment de tout langage informatique.
- Le **code source** est l'implémentation de cet algorithme dans un langage de programmation régi par une syntaxe stricte (ici Python).
- L'**interpréteur Python** est le programme qui analyse votre code source, le traduit en instructions intermédiaires (*bytecode*) et fait exécuter les opérations correspondantes par le processeur.

En Machine Learning, cette distinction est fondamentale : un même algorithme (par exemple calculer une moyenne ou entraîner une régression linéaire) peut être écrit en Python, en C++ ou en Julia, mais Python s'est imposé comme le langage de référence grâce à sa lisibilité et à son écosystème scientifique.

---

## 2. Explication structurée

### De l'idée au programme exécuté

Un programme informatique suit presque toujours le modèle **Entrée → Traitement → Sortie** :

```text
[ Entrées (données) ] ---> [ Algorithme (code source .py) ] ---> [ Sorties (résultats) ]
```

Prenons un exemple simple : déterminer si un modèle de Machine Learning atteint une précision moyenne d'au moins 80 % sur plusieurs expériences.

1. **En langage naturel (algorithme / pseudo-code)** :
   - Recevoir une liste de scores.
   - Additionner tous les scores et compter combien il y en a.
   - Diviser la somme par le nombre de scores pour obtenir la moyenne.
   - Comparer la moyenne au seuil de 80 % et afficher le résultat.
2. **En code source Python** : on traduit chaque étape en instructions Python valides dans un fichier `.py`.
3. **À l'exécution** : l'interpréteur Python lit le fichier et produit le résultat.

### Langage compilé vs langage interprété (et le cas réel de Python)

Le processeur d'un ordinateur n'exécute directement que du **code machine** (des suites de `0` et de `1`, voir `2.1`). Deux grandes familles d'outils font le pont entre le code source et la machine :

| Approche | Principe | Exemples | Points forts / compromis |
| :--- | :--- | :--- | :--- |
| **Compilation** | Un *compilateur* traduit tout le code source en un exécutable binaire avant toute exécution. | C, C++, Rust | Exécution très rapide, détection précoce de nombreuses erreurs, mais étape de compilation nécessaire. |
| **Interprétation** | Un *interpréteur* lit et exécute le programme au fil de l'eau, sans produire d'exécutable natif autonome. | Python, Ruby | Développement rapide, interactivité immédiate, portabilité, mais exécution brute plus lente en Python pur. |

**Précision technique importante sur CPython (l'implémentation de référence de Python)** :
En réalité, CPython ne lit pas le texte brut ligne par ligne à la volée. Il procède en deux étapes transparentes pour vous :

```text
Code source (.py)
   │
   ▼  [ Compilation interne en bytecode ]
Bytecode (.pyc dans __pycache__/)
   │
   ▼  [ Machine virtuelle Python (PVM) ]
Exécution sur le processeur (CPU)
```

1. **Analyse et compilation en *bytecode*** : CPython vérifie la syntaxe du fichier `.py` et le traduit en instructions intermédiaires appelées *bytecode* (parfois mises en cache dans un dossier `__pycache__`).
2. **Exécution par la machine virtuelle Python (PVM)** : la PVM interprète ce bytecode instruction par instruction.

### Pourquoi Python domine le Machine Learning malgré sa vitesse brute ?

Si Python pur est plus lent que C ou C++, pourquoi est-il le langage numéro 1 en ML ?
- **Productivité et lisibilité** : on prototype, lit et maintient des pipelines complexes bien plus vite.
- **Le meilleur des deux mondes** : les bibliothèques numériques comme NumPy, PyTorch ou scikit-learn utilisent Python comme *interface de pilotage*, mais délèguent les calculs matriciels intensifs à du code compilé en C, C++ ou CUDA (GPU).

### Syntaxe vs sémantique

Lorsque vous écrivez un programme, deux types d'erreurs peuvent survenir :
- **Erreur de syntaxe** (*SyntaxError*) : vous avez enfreint les règles grammaticales de Python (parenthèse oubliée, faute sur un mot-clé). L'interpréteur refuse même de lancer le programme.
- **Erreur sémantique (logique)** : le code est syntaxiquement valide et s'exécute sans planter, mais il ne calcule pas ce que vous vouliez (par exemple diviser par un mauvais nombre). **Ce sont les erreurs les plus dangereuses en ingénierie ML**, car le programme affiche un score qui semble plausible mais qui est faux.

---

## 3. Pratique / Code

Voici la traduction complète en Python de notre algorithme de validation d'expériences, accompagnée de l'identification de l'interpréteur qui exécute le fichier.

Le fichier exécutable se trouve dans [`exercises/algorithm_demo.py`](exercises/algorithm_demo.py).

```python
"""Démonstration 3.1 : d'un algorithme simple à un programme Python exécuté par l'interpréteur."""

import platform

# Étape 1 : Définir les entrées (scores de précision de 4 expériences en %)
scores = [78.5, 82.0, 84.5, 81.0]
seuil_minimal = 80.0

# Étape 2 : Calculer la moyenne (algorithme : somme divisée par le nombre d'éléments)
total = 0.0
nombre_experiences = 0

for score in scores:
    total = total + score
    nombre_experiences = nombre_experiences + 1

moyenne = total / nombre_experiences

# Étape 3 : Prendre une décision à partir du résultat
est_valide = moyenne >= seuil_minimal

# Étape 4 : Afficher les résultats et des informations sur l'interpréteur
print(f"Interpréteur utilisé : {platform.python_implementation()} {platform.python_version()}")
print(f"Scores mesurés       : {scores}")
print(f"Moyenne calculée     : {moyenne:.2f} %")
print(f"Seuil minimal        : {seuil_minimal:.2f} %")
print(f"Modèle retenu ?      : {est_valide}")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/01_what_is_programming/exercises/algorithm_demo.py"
```

Sortie vérifiée (la version exacte de Python dépend de votre installation locale) :

```text
Interpréteur utilisé : CPython 3.14.7
Scores mesurés       : [78.5, 82.0, 84.5, 81.0]
Moyenne calculée     : 81.50 %
Seuil minimal        : 80.00 %
Modèle retenu ?      : True
```

**Ce que cet exemple montre :**
- Chaque bloc de code correspond directement à une étape de l'algorithme : **Entrées → Calcul → Décision → Sortie**.
- Le script est exécuté par **CPython**, l'implémentation officielle de Python.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Coder immédiatement sans réfléchir à l'algorithme** | On produit un code confus, difficile à déboguer et qui oublie des cas limites (ex. liste vide). | Écrire d'abord les étapes en 3 à 5 lignes de français (pseudo-code) avant d'ouvrir l'éditeur. |
| **Croire qu'un code sans erreur est forcément juste** | L'interpréteur détecte les erreurs de syntaxe et d'exécution, jamais les erreurs de logique métier ou mathématique. | Vérifier le résultat à la main sur un petit exemple connu avant de faire confiance au programme. |
| **Penser que Python est « trop lent pour le ML »** | On risque de rejeter l'écosystème standard ou d'optimiser prématurément du code qui n'est pas le goulot d'étranglement. | Écrire un code Python clair, puis déléguer les calculs lourds aux bibliothèques optimisées (NumPy, PyTorch, C/C++). |
| **Ignorer le dossier `__pycache__`** | Commiter ces fichiers de bytecode générés pollue l'historique Git et crée des conflits inutiles. | Ajouter `__pycache__/` et `*.pyc` dans le fichier `.gitignore` dès le début du projet. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre un **algorithme** et un **code source** ? Donne un exemple concret.
2. Que fait l'interpréteur **CPython** entre le moment où vous lancez `python3 script.py` et l'affichage du résultat à l'écran ?
3. Pourquoi une erreur **sémantique** est-elle généralement plus coûteuse à détecter qu'une erreur de **syntaxe** ?

### Mini-exercice pratique

1. Écris sur papier (ou en commentaire) l'algorithme permettant de calculer la **plus grande valeur** parmi 4 scores de précision.
2. Modifie [`exercises/algorithm_demo.py`](exercises/algorithm_demo.py) pour ajouter une 5e valeur (`75.0`) dans `scores`, puis relance le script. Vérifie à la main que la nouvelle moyenne affichée (`80.20 %`) est correcte et observe si `est_valide` reste `True`.

---

## 6. À retenir

- **Programmer**, c'est traduire la résolution d'un problème en une suite d'instructions exactes et sans ambiguïté.
- Un **algorithme** est la logique abstraite (indépendante du langage) ; le **code source** est son implémentation dans un langage précis comme Python.
- L'interpréteur **CPython** compile le code source en *bytecode*, puis l'exécute via la machine virtuelle Python (PVM).
- Python est le langage dominant en Machine Learning car il combine **lisibilité** pour l'humain et **vitesse** grâce à des bibliothèques scientifiques dont les calculs intensifs sont implémentés en C/C++/CUDA.
- L'absence d'erreur de syntaxe ne garantit jamais l'absence d'erreur logique : il faut toujours valider ses résultats.

---

## Références

- Documentation officielle Python — *The Python Tutorial* : https://docs.python.org/3/tutorial/
- Documentation officielle Python — *Glossary (bytecode, CPython, interpreter)* : https://docs.python.org/3/glossary.html
- Allen B. Downey, *Think Python: How to Think Like a Computer Scientist* (3e éd., O'Reilly) — Chapitre 1 (« Programming as a way of thinking »).
- Thomas H. Cormen, Charles E. Leiserson, Ronald L. Rivest & Clifford Stein, *Introduction to Algorithms* (CLRS, 4e éd., MIT Press) — Chapitre 1 (« The Role of Algorithms in Computing »).
