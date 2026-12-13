# 2.1. Fonctionnement d'un ordinateur

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 2 — Environnement de développement
- **Point du sommaire** : `2.1. Fonctionnement d'un ordinateur` (`sources/table_of_contents.md`)

---

## 1. Intuition

Pour beaucoup de débutants, un ordinateur reste un système opaque dans lequel on tape du code Python qui affiche un résultat. En tant qu'ingénieur en Machine Learning, comprendre le fonctionnement réel du matériel (processeur, mémoire, stockage) n'est pas un luxe académique : c'est ce qui explique pourquoi un entraînement prend 10 secondes ou 3 heures, pourquoi un script plante avec une erreur `MemoryError` (ou `CUDA Out of Memory`), ou pourquoi `0.1 + 0.2` ne vaut pas exactement `0.3`.

Concrètement, l'exécution d'un programme repose sur la coordination de cinq composants matériels aux rôles distincts :
- Le **processeur (CPU)** : doté de quelques cœurs rapides et polyvalents, il décode et exécute les instructions du programme étape par étape.
- Les **registres et caches (L1/L2/L3)** : mémoires intégrées au CPU, de très faible capacité (quelques octets à quelques mégaoctets), mais accessibles en quelques nanosecondes pour alimenter directement les calculs en cours.
- La **mémoire vive (RAM)** : mémoire de travail volatile (vidée à l'extinction de la machine) qui stocke les programmes actifs et les données chargées (tableaux NumPy, tenseurs, poids d'un modèle).
- Le **stockage persistant (SSD / HDD)** : mémoire non volatile de grande capacité destinée à conserver les fichiers, datasets et checkpoints entre deux exécutions, avec une latence nettement supérieure à celle de la RAM.
- Le **GPU** (carte graphique) : processeur spécialisé composé de milliers de cœurs plus simples, conçu pour exécuter la même opération arithmétique simultanément sur de grands tableaux de nombres (calcul massivement parallèle).

---

## 2. Explication structurée

### L'architecture de von Neumann

La quasi-totalité des ordinateurs modernes repose sur le modèle dit de **von Neumann** (formalisé en 1945) : les **instructions du programme** et les **données** résident dans la **même mémoire** et transitent par des bus de communication vers le processeur.

```text
+-------------------------------------------------------+
|                   CPU (Processeur)                    |
|  [ Unité de contrôle ]   [ UAL (Calculs) ]            |
|  [ Registres / PC ]      [ Caches L1 / L2 / L3 ]      |
+---------------------------+---------------------------+
                            |  Bus (données, adresses, contrôle)
                            v
+---------------------------+---------------------------+
|                 Mémoire vive (RAM)                    |
|         (Instructions du programme + Données)         |
+---------------------------+---------------------------+
                            |
                            v
+-------------------------------------------------------+
|  Stockage persistant (SSD/HDD)  &  Entrées/Sorties    |
+-------------------------------------------------------+
```

À chaque battement d'horloge (mesuré en **GHz**, soit des milliards de cycles par seconde), le CPU exécute en boucle le cycle **Fetch – Decode – Execute** :
1. **Fetch (Récupération)** : lit en mémoire l'instruction pointée par le *Program Counter* (`PC`).
2. **Decode (Décodage)** : l'unité de contrôle identifie l'opération à réaliser (`ADD`, `LOAD`, `MUL`, saut conditionnel...).
3. **Execute (Exécution)** : l'Unité Arithmétique et Logique (UAL) effectue le calcul sur les registres et met à jour le résultat.

### Tout est binaire : bits, octets et types de données

Au niveau matériel, un circuit électronique distingue deux états de tension : `0` et `1` (**bit**, *binary digit*). Les bits sont regroupés par paquets de 8 appelés **octets** (*bytes*).

| Type de donnée | Représentation typique | Impact concret en Machine Learning |
| :--- | :--- | :--- |
| **Entier** (`int32`, `int64`) | Base 2 (complément à deux pour les négatifs) | Indices, identifiants, labels de classes (`0`, `1`, ...). |
| **Flottant** (`float64`, `float32`, `float16`) | Norme **IEEE 754** (signe + exposant + mantisse) | Poids des modèles et données numériques. `float32` divise la RAM par 2 par rapport à `float64` ; `float16`/`bfloat16` accélèrent l'entraînement Deep Learning au prix d'une précision réduite. |
| **Texte** (ASCII / UTF-8) | Suite de codes numériques mappés à des caractères | Prétraitement NLP : encodage cohérent en `UTF-8` indispensable pour éviter les erreurs de lecture de fichiers. |

### La hiérarchie mémoire : le vrai goulot d'étranglement

Un CPU moderne calcule beaucoup plus vite que la mémoire ne peut lui livrer les données. D'où une **hiérarchie mémoire** arbitrant vitesse, capacité et coût :

| Niveau | Capacité typique | Latence approximative | Volatil ? | Rôle |
| :--- | :--- | :--- | :--- | :--- |
| **Registres CPU** | Quelques centaines d'octets | < 1 ns | Oui | Opérandes du calcul en cours. |
| **Caches L1 / L2 / L3** | De quelques Kio à quelques dizaines de Mio | ~1 à 20 ns | Oui | Copies rapides des données récemment utilisées. |
| **RAM (DDR)** | 8 Go à 1 To+ | ~50 à 100 ns | Oui | Programmes en cours, tableaux NumPy/PyTorch chargés. |
| **SSD (NVMe)** | 256 Go à plusieurs To | ~10 à 100 µs | Non | Datasets stockés, checkpoints de modèles, code source. |

### CPU vs GPU en Machine Learning

- **CPU** : quelques cœurs (4 à 128) très rapides, excellents pour le code séquentiel, les branchements complexes (`if/else`), le prétraitement de données et les modèles tabulaires classiques.
- **GPU** : des milliers de petits cœurs optimisés pour le calcul parallèle sur des matrices et des tenseurs (multiplications matricielles massives des réseaux de neurones). Attention : transférer sans cesse de petits blocs de données entre RAM (CPU) et VRAM (GPU) détruit le gain de performance.

---

## 3. Pratique / Code

Le script [`exercises/hardware_and_memory_demo.py`](exercises/hardware_and_memory_demo.py) illustre trois réalités matérielles avec la bibliothèque standard Python :
1. L'encodage binaire d'un entier, d'un caractère et d'un flottant IEEE 754 (`float32`).
2. L'écart massif d'empreinte mémoire entre une `list[float]` Python et des tableaux contigus typés (`float64` vs `float32`), exactement la raison pour laquelle NumPy et PyTorch existent.
3. Un mini-simulateur du cycle **Fetch – Decode – Execute** d'un CPU.

Extrait clé (comparaison mémoire) :

```python
py_list = [float(i) for i in range(n_elements)]
arr_f64 = array("d", py_list)  # double précision : 8 octets / élément
arr_f32 = array("f", py_list)  # simple précision : 4 octets / élément
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/01_how_computers_work/exercises/hardware_and_memory_demo.py"
```

Sortie réelle vérifiée :

```text
=== 1. Représentation binaire ===
Entier 42 en binaire (8 bits) : 00101010
Caractère 'A' -> code ASCII 65 -> binaire : 01000001
Flottant 3.14 en float32 (32 bits) : 01000000010010001111010111000011
Valeur relue depuis float32           : 3.1400001049

=== 2. Empreinte mémoire pour 100,000 nombres ===
list[float] Python (objets + pointeurs) :   3126.0 Kio
array('d') contigu (float64, 8 o/val)   :    781.3 Kio
array('f') contigu (float32, 4 o/val)   :    390.7 Kio
Facteur de réduction (list -> float32)  : x8.0

=== 3. Simulation du cycle CPU (Fetch-Decode-Execute) ===
  PC=0 | LOAD 10        -> ACC=10
  PC=1 | ADD  5         -> ACC=15
  PC=2 | MUL  3         -> ACC=45
  PC=3 | HALT           -> Fin du programme (ACC=45)
Résultat final dans le registre ACC : 45
```

Observez deux faits marquants dans cette sortie :
- `3.14` stocké en `float32` devient `3.1400001049` : les flottants binaires sont des **approximations** finies.
- Stocker 100 000 nombres dans un tableau contigu `float32` consomme **8 fois moins de RAM** qu'une `list` Python classique (car chaque élément d'une liste Python est un objet complet accompagné d'un pointeur mémoire).

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Comparer des flottants avec `==`** | `0.1 + 0.2` vaut `0.30000000000000004` en IEEE 754 : un test `==` échoue silencieusement. | Utiliser `math.isclose(a, b)` (ou `np.isclose` en NumPy) avec une tolérance explicite. |
| **Charger un énorme dataset en `list` Python ou `float64` par défaut** | Saturation rapide de la RAM et lenteur de lecture (mauvaise localité cache). | Utiliser des tableaux contigus typés (`float32`, `int32`) ou charger les données par lots (*streaming* / *mini-batches*). |
| **Croire qu'un GPU accélère tout code Python** | Les boucles Python séquentielles et les transferts CPU↔GPU fréquents sont souvent plus lents que le CPU seul. | Réserver le GPU aux opérations vectorisées/matricielles denses et minimiser les allers-retours mémoire. |
| **Confondre RAM et stockage disque** | Avoir 500 Go libres sur SSD n'empêche pas un crash mémoire si le programme dépasse 16 Go de RAM. | Estimer la taille mémoire d'un tableau (`n_éléments × octets_par_élément`) avant de le charger intégralement. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi une liste Python de 100 000 flottants consomme-t-elle beaucoup plus de RAM qu'un tableau contigu `float32` ?
2. Quelle est la différence fondamentale de conception entre un CPU et un GPU, et pourquoi cela compte-t-il en Deep Learning ?
3. Si tu disposes d'une matrice de `100 000 × 1 000` nombres en `float32` (4 octets par nombre), combien de mégaoctets (Mo) occupe-t-elle environ en RAM ?

### Mini-exercice pratique

Modifie [`exercises/hardware_and_memory_demo.py`](exercises/hardware_and_memory_demo.py) pour :
1. Ajouter une instruction `SUB` (soustraction) dans `run_mini_cpu`.
2. Exécuter le programme qui calcule `((20 - 4) * 2) + 8` et vérifier que `ACC` vaut `40`.
3. Tester `demo_binary_representation` avec `0.1` et observer l'écart entre la valeur décimale et la valeur relue depuis `float32`.

---

## 6. À retenir

- Un ordinateur repose sur l'architecture de **von Neumann** : le **CPU** exécute en boucle le cycle *Fetch – Decode – Execute* sur des instructions et données stockées en mémoire.
- Toute information (entier, texte, image, poids d'un modèle) est représentée en **binaire** ; les flottants suivent la norme **IEEE 754** et comportent une précision finie.
- La **hiérarchie mémoire** (registres → caches → RAM → SSD) gouverne en grande partie les performances réelles d'un programme.
- Le choix du **type numérique** (`float32` vs `float64`) et de la **disposition contiguë en mémoire** divise drastiquement l'empreinte RAM et accélère les calculs ML.
- Le **CPU** excelle en logique séquentielle ; le **GPU** excelle en calcul matriciel massivement parallèle.

---

## Références

- Randal E. Bryant & David R. O'Hallaron, *Computer Systems: A Programmer's Perspective* (3e éd., Pearson) — Chapitres 1 et 2.
- David A. Patterson & John L. Hennessy, *Computer Organization and Design* (Morgan Kaufmann).
- Documentation officielle Python 3 : modules [`struct`](https://docs.python.org/3/library/struct.html), [`array`](https://docs.python.org/3/library/array.html) et section *Floating-Point Arithmetic: Issues and Limitations* (`docs.python.org/3/tutorial/floatingpoint.html`).
