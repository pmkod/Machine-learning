# 2.2. Introduction aux systèmes d'exploitation

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 2 — Environnement de développement
- **Point du sommaire** : `2.2. Introduction aux systèmes d'exploitation` (`sources/table_of_contents.md`)

---

## 1. Intuition

Sans système d'exploitation, votre script Python devrait lui-même adresser directement les secteurs physiques du SSD, gérer l'accès concurrent au processeur avec le navigateur web, piloter la carte réseau et allouer manuellement des adresses mémoire sans écraser les autres programmes.

Le **système d'exploitation** (*Operating System*, **OS** — comme Linux, macOS ou Windows) est la **couche logicielle d'intermédiation** située entre le matériel et vos applications. Il fournit deux services essentiels :
1. **L'abstraction** : au lieu de manipuler des cylindres de disque ou des adresses physiques, vous manipulez des concepts simples et uniformes (*fichiers*, *dossiers*, *processus*, *sockets*).
2. **L'arbitrage et l'isolation** : il partage le CPU, la RAM et le disque entre des dizaines de programmes simultanés tout en empêchant un programme buggé de corrompre les autres.

---

## 2. Explication structurée

### Architecture en couches : noyau (*kernel*) vs espace utilisateur (*user space*)

```text
+-------------------------------------------------------------------+
|  Espace utilisateur (User Space)                                  |
|  [ Terminal / Shell ]   [ Python / PyTorch ]   [ VS Code ]        |
+---------------------------------+---------------------------------+
                                  |  Appels système (syscalls : open, read, fork...)
                                  v
+---------------------------------+---------------------------------+
|  Noyau (Kernel Space)                                             |
|  [ Ordonnanceur CPU ] [ Mémoire virtuelle ] [ Système de fichiers]|
|  [ Pilotes matériels (Drivers : GPU, SSD, Réseau) ]               |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|  Matériel (CPU, RAM, GPU, Disque, Carte réseau)                   |
+-------------------------------------------------------------------+
```

- **Noyau (*Kernel*)** : cœur privilégié de l'OS. Lui seul a le droit d'accéder directement au matériel.
- **Espace utilisateur (*User Space*)** : là où tournent vos programmes Python, votre éditeur et votre terminal. Pour lire un fichier ou allouer de la mémoire, un programme fait une demande contrôlée au noyau : un **appel système** (*syscall*).

### Les 4 concepts d'OS indispensables en ingénierie ML

1. **Processus et Threads**
   - Un **processus** est un programme en cours d'exécution. Il possède un identifiant unique (**PID**), un processus parent (**PPID**), et son propre **espace mémoire isolé**.
   - Un **thread** (*fil d'exécution*) vit à l'intérieur d'un processus et **partage la mémoire** avec les autres threads du même processus.
   - *Lien ML* : en Python, le **GIL** (*Global Interpreter Lock*, dans CPython standard) limite l'exécution simultanée de threads Python purs sur plusieurs cœurs CPU ; pour paralléliser du calcul CPU, on utilise souvent le **multiprocessing** (plusieurs processus) ou des bibliothèques natives C/C++ (NumPy, PyTorch) qui relâchent le GIL.

2. **Mémoire virtuelle**
   - L'OS donne à chaque processus l'illusion de posséder une grande mémoire privée et continue, qu'il traduit de manière transparente vers la RAM physique (et parfois le disque via le *swap*).
   - Si un entraînement consomme toute la RAM disponible, le noyau Linux peut déclencher l'**OOM Killer** (*Out-Of-Memory Killer*) et tuer brutalement votre processus Python (`Killed`, code `137`).

3. **Système de fichiers et permissions**
   - Organise les données en arborescence hiérarchique.
   - Différence notable : **Linux et macOS** utilisent `/` et distinguent la casse (sur Linux, `Data.csv` ≠ `data.csv`) ; **Windows** utilise traditionnellement `\` et est insensible à la casse par défaut.
   - Sur Unix/Linux, chaque fichier possède des **permissions** (lecture `r`, écriture `w`, exécution `x`) pour le propriétaire, le groupe et les autres.

4. **Variables d'environnement et codes de retour**
   - **Variables d'environnement** : paires `CLÉ=VALEUR` transmises par un processus parent à ses enfants (ex. `PATH` pour trouver les exécutables, `CUDA_VISIBLE_DEVICES` pour choisir le GPU, ou clés API sans jamais les écrire en dur dans le code).
   - **Code de retour (*exit code*)** : entier renvoyé au parent à la fin d'un programme (`0` = succès, non nul = erreur). C'est la base de l'automatisation des pipelines (scripts bash, CI/CD).

### Comparatif rapide des OS en Machine Learning

| OS | Forces | Usage typique en ML |
| :--- | :--- | :--- |
| **Linux** (Ubuntu, Debian, etc.) | Standard des serveurs, conteneurs Docker, clusters GPU et cloud. | **Environnement de production et d'entraînement** quasi universel. |
| **macOS** | Base Unix (POSIX), terminal proche de Linux, puces Apple Silicon efficaces. | Très répandu en **poste de développement** local. |
| **Windows** | Très répandu sur poste personnel ; support GPU local possible. | Utilisé en dev, idéalement avec **WSL2** (sous-système Linux) pour retrouver l'écosystème Linux. |

---

## 3. Pratique / Code

Le script [`exercises/os_processes_and_env.py`](exercises/os_processes_and_env.py) interagit avec votre OS via la bibliothèque standard (`os`, `platform`, `subprocess`, `pathlib`) pour observer un processus, lancer un processus enfant avec une variable d'environnement dédiée, capturer un code de retour d'erreur et construire des chemins portables.

Extrait clé (lancement d'un processus enfant isolé) :

```python
child_env = os.environ.copy()
child_env["ML_RUN_MODE"] = "training"

completed = subprocess.run(
    [sys.executable, "-c", child_code],
    env=child_env,
    capture_output=True,
    text=True,
    check=False,
)
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/02_operating_systems_intro/exercises/os_processes_and_env.py"
```

Exemple de sortie réelle vérifiée (l'OS et les PID varient selon votre machine et chaque exécution) :

```text
=== 1. Processus courant ===
Système d'exploitation : Darwin (x86_64)
PID du processus       : 26157
PPID (processus parent): 26155
Répertoire courant     : Apprentissage machine learning

=== 2. Processus enfant et variables d'environnement ===
Sortie standard enfant : Enfant PID=26158, parent=26157, ML_RUN_MODE=training
Code de retour (exit)  : 0 (0 = succès)
ML_RUN_MODE côté parent: <non défini>

=== 3. Signalement d'erreur via code de retour ===
Code de retour : 2 (non nul = erreur)
Sortie d'erreur: Fichier manquant

=== 4. Chemins portables avec pathlib ===
Chemin construit : data/raw/train.csv
Nom du fichier   : train.csv (extension : .csv)
```

Remarquez deux propriétés fondamentales démontrées par cette sortie :
- Le `parent` du processus enfant (`26157`) est exactement le `PID` du processus Python principal.
- La variable `ML_RUN_MODE=training` est visible par l'enfant, mais reste `<non défini>` côté parent : **l'environnement se propage du parent vers l'enfant, jamais dans le sens inverse**.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Écrire des chemins en dur avec `\` ou un chemin absolu (`/Users/alice/...`)** | Le code casse dès qu'il est exécuté sur un autre OS ou sur un serveur cloud. | Utiliser `pathlib.Path` et des chemins relatifs à la racine du projet ou configurables par variable d'environnement. |
| **Mettre des secrets (clés API, mots de passe) dans le code source** | Risque majeur de fuite lors d'un `git push`. | Lire les secrets via `os.environ.get("API_KEY")` (ou un fichier `.env` ignoré par Git). |
| **Ignorer le code de retour d'un sous-processus** | Un pipeline continue à tourner sur des données corrompues ou manquantes après un échec silencieux. | Vérifier `returncode == 0` ou passer `check=True` à `subprocess.run`. |
| **Dépendre de la casse sur macOS/Windows puis déployer sur Linux** | `Model.pt` trouvé localement provoque un `FileNotFoundError` sur serveur Linux si le code cherche `model.pt`. | Adopter une convention stricte en minuscules `snake_case` pour tous les fichiers. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre un **processus** et un **thread** en termes d'isolation mémoire ?
2. Pourquoi la variable `ML_RUN_MODE` définie pour le processus enfant n'est-elle pas modifiée dans le processus parent ?
3. Pourquoi Linux est-il incontournable pour un ingénieur ML, même s'il développe au quotidien sur macOS ou Windows ?

### Mini-exercice pratique

Modifie [`exercises/os_processes_and_env.py`](exercises/os_processes_and_env.py) pour :
1. Passer une deuxième variable d'environnement `ML_SEED="42"` au processus enfant et l'afficher depuis l'enfant.
2. Ajouter un appel `subprocess.run` qui vérifie la version de Python via `[sys.executable, "--version"]` et affiche la sortie ainsi que le code de retour.

---

## 6. À retenir

- Le **système d'exploitation** abstrait le matériel et arbitre l'accès au CPU, à la RAM et aux fichiers entre tous les programmes.
- Le **noyau (*kernel*)** détient les privilèges matériels ; vos programmes tournent en **espace utilisateur** et passent par des appels système.
- Un **processus** dispose de son propre PID et d'une mémoire isolée ; les **variables d'environnement** se transmettent uniquement du parent vers l'enfant.
- Un **code de retour** `0` signifie succès, toute valeur non nulle signale une erreur exploitable par vos scripts d'automatisation.
- Pour écrire du code Python portable entre macOS, Windows et Linux, utilisez `pathlib.Path` et respectez la sensibilité à la casse de Linux.

---

## Références

- Remzi H. Arpaci-Dusseau & Andrea C. Arpaci-Dusseau, *Operating Systems: Three Easy Pieces* (OSTEP, librement accessible sur `ostep.org`).
- Andrew S. Tanenbaum & Herbert Bos, *Modern Operating Systems* (Pearson).
- Documentation officielle Python 3 : modules [`os`](https://docs.python.org/3/library/os.html), [`subprocess`](https://docs.python.org/3/library/subprocess.html) et [`pathlib`](https://docs.python.org/3/library/pathlib.html).
