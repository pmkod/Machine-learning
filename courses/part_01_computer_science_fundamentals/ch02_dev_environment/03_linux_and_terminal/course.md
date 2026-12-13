# 2.3. Linux et commandes du terminal

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 2 — Environnement de développement
- **Point du sommaire** : `2.3. Linux et commandes du terminal` (`sources/table_of_contents.md`)

---

## 1. Intuition

Quand on débute, on utilise surtout une interface graphique (cliquer sur des dossiers, glisser-déposer des fichiers). Mais dès qu'on travaille en Machine Learning — lancer un entraînement sur un serveur distant sans écran via SSH, inspecter un fichier CSV de 5 Go, automatiser un nettoyage de données ou gérer Git — l'interface graphique devient lente, non reproductible ou tout simplement absente.

Le **terminal** (ou *shell*, comme `bash` ou `zsh`) est une **interface textuelle directe avec le système d'exploitation**. Sa grande force repose sur la **philosophie Unix** : disposer de petits outils simples, spécialisés et combinables entre eux via les flux standards et les pipes pour automatiser des tâches complexes en une seule ligne reproductible.

---

## 2. Explication structurée

### Terminal, Shell et Arborescence Unix

- **Terminal** : l'application fenêtre qui affiche le texte et lit votre clavier.
- **Shell** (`bash`, `zsh`) : l'interpréteur de commandes qui tourne à l'intérieur du terminal.
- **Arborescence** : sous Linux/macOS, tout part d'une racine unique `/`.
  - `~` désigne votre répertoire personnel (ex. `/home/alice` ou `/Users/alice`).
  - `.` désigne le dossier courant ; `..` désigne le dossier parent.
  - Un **chemin absolu** commence par `/` ; un **chemin relatif** part du dossier courant.

### Les 3 flux standards et la composition (Pipes & Redirections)

Chaque commande Unix communique via trois canaux standards :

```text
stdin (0 : entrée) ---> [ Commande / Script ] ---> stdout (1 : sortie normale)
                                              ---> stderr (2 : messages d'erreur / logs)
```

C'est ce qui permet de chaîner des commandes :
- **Pipe `|`** : envoie le `stdout` d'une commande dans le `stdin` de la suivante (`cat logs.txt | grep "acc=" | wc -l`).
- **Redirection `>`** : écrit `stdout` dans un fichier (écrase le fichier existant) ; **`>>`** ajoute à la fin.
- **Redirection d'erreur `2>`** : redirige `stderr` séparément (ex. `python3 train.py > results.txt 2> errors.log`).
- **Chaînage conditionnel `&&`** : exécute la commande suivante **uniquement si** la précédente a réussi (code retour `0`).

### Commandes essentielles du quotidien d'un ingénieur ML

| Catégorie | Commandes clés | Usage concret en ML |
| :--- | :--- | :--- |
| **Navigation** | `pwd`, `ls -la`, `cd <dir>` | Vérifier où l'on est, lister les fichiers cachés (`.git`, `.venv`, `.env`). |
| **Fichiers & dossiers** | `mkdir -p`, `cp -r`, `mv`, `rm` | Créer des dossiers de sorties, déplacer des checkpoints, nettoyer des artefacts. |
| **Inspection rapide** | `head -n 5`, `tail -n 20`, `wc -l`, `less` | Regarder les premières lignes d'un énorme CSV sans le charger en mémoire, compter le nombre de lignes. |
| **Recherche & filtrage** | `grep`, `find`, `sort`, `uniq` | Chercher une métrique ou une erreur dans des logs, trouver tous les fichiers `.py` ou `.csv`. |
| **Permissions & processus** | `chmod +x`, `ps aux`, `kill <PID>`, `htop` | Rendre un script exécutable, surveiller la RAM/CPU, arrêter un script bloqué. |
| **Environnement & réseau** | `which python3`, `env`, `export`, `ssh` | Vérifier quel binaire est appelé, se connecter à un serveur GPU distant. |

### Lire les permissions Unix en 10 secondes

Quand vous tapez `ls -l`, une ligne commence par 10 caractères, par exemple `-rwxr-xr--` :
- `1er caractère` : `-` (fichier normal) ou `d` (dossier).
- `rwx` (propriétaire) : lecture (`r`=4), écriture (`w`=2), exécution (`x`=1) → `7`.
- `r-x` (groupe) : lecture + exécution → `5`.
- `r--` (autres) : lecture seule → `4`.
D'où la notation octale `chmod 754 script.sh` (ou plus lisible : `chmod +x script.sh`).

---

## 3. Pratique / Code

Un bon script Python de ML s'intègre naturellement dans le terminal Unix : il accepte des options (`argparse`), lit éventuellement depuis `stdin`, écrit les **données utiles** sur `stdout`, écrit les **avertissements/diagnostics** sur `stderr` et renvoie un **code de retour** explicite.

Le script [`exercises/cli_log_pipeline.py`](exercises/cli_log_pipeline.py) met en œuvre ce modèle sur des logs d'entraînement simulés.

Extrait clé (séparation `stdout` / `stderr`) :

```python
for line in kept:
    print(line)  # stdout : données filtrées, exploitables par un pipe |

print(
    f"[INFO] {len(kept)} ligne(s) retenue(s) (acc >= {args.min_acc:.2f}), "
    f"{invalid_count} ligne(s) invalide(s).",
    file=sys.stderr,  # stderr : journalisation séparée des données
)
```

Exécution directe depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/03_linux_and_terminal/exercises/cli_log_pipeline.py"
```

Sortie réelle vérifiée :

```text
[AVERTISSEMENT] Ligne ignorée : ligne_corrompue_sans_metriques
epoch=3 loss=0.390 acc=0.855
epoch=4 loss=0.310 acc=0.892
epoch=5 loss=0.260 acc=0.915
[INFO] 3 ligne(s) retenue(s) (acc >= 0.85), 1 ligne(s) invalide(s).
```

Utilisation avec un **pipe Unix** (`stdin` + option `--min-acc`) :

```bash
printf "epoch=1 acc=0.70\nepoch=2 acc=0.92\n" | python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/03_linux_and_terminal/exercises/cli_log_pipeline.py" --from-stdin --min-acc 0.90
```

Sortie réelle vérifiée :

```text
epoch=2 acc=0.92
[INFO] 1 ligne(s) retenue(s) (acc >= 0.90), 0 ligne(s) invalide(s).
```

Si vous redirigez la sortie vers un fichier (`> best_epochs.txt`), seules les lignes propres (`epoch=...`) sont écrites dans le fichier, tandis que les messages `[AVERTISSEMENT]` et `[INFO]` restent visibles à l'écran sur `stderr` !

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Exécuter `rm -rf` sans vérifier le chemin** | Sous Unix, `rm` supprime définitivement **sans corbeille** ; une espace ou variable vide peut détruire un dossier entier. | Toujours tester le motif avec `ls` d'abord, et éviter `rm -rf` sur des variables non vérifiées. |
| **Oublier les guillemets autour des chemins contenant des espaces** | Le shell découpe sur les espaces : `cd Mon Dossier` passe deux arguments distincts et échoue. | Toujours entourer les chemins de guillemets (`cd "Mon Dossier"`) et nommer ses dossiers en `snake_case` sans espaces. |
| **Mélanger données et logs sur `stdout`** | Impossible de réutiliser proprement la sortie dans un pipe (`\|`) ou de la parser automatiquement. | Écrire les résultats sur `stdout` et les logs/erreurs sur `stderr`. |
| **Utiliser `sudo` par réflexe dès qu'une commande échoue** | Peut casser les permissions de votre dossier utilisateur ou polluer le Python système. | Comprendre l'erreur de permission avant d'élever les privilèges ; ne jamais lancer `sudo pip install`. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre `>` et `>>`, et entre `stdout` et `stderr` ?
2. Que fait la commande `head -n 20 dataset.csv | grep "ERROR" | wc -l` ?
3. Pourquoi est-il dangereux de lancer `rm -rf $BUILD_DIR/` dans un script shell sans vérifier que `$BUILD_DIR` n'est pas vide ?

### Mini-exercice pratique

1. Depuis la racine du projet, lance [`exercises/cli_log_pipeline.py`](exercises/cli_log_pipeline.py) avec `--min-acc 0.90` et vérifie combien de lignes sont retenues.
2. Teste un seuil invalide (`--min-acc 1.5`), puis affiche le code de retour dans le terminal avec `echo $?` (tu dois obtenir `2`).
3. Modifie le script pour ajouter une option `--max-loss` (flottant optionnel) qui ne conserve que les lignes dont `loss <= max_loss` lorsque le champ `loss` est présent.

---

## 6. À retenir

- Le **terminal** (via un shell comme `bash` ou `zsh`) est l'outil de référence pour automatiser, inspecter des données volumineuses et travailler sur des serveurs Linux distants.
- Les commandes essentielles (`pwd`, `ls`, `cd`, `head`, `tail`, `grep`, `wc`, `find`, `chmod`, `which`) couvrent 80 % des besoins quotidiens.
- Les trois flux standards (**`stdin`**, **`stdout`**, **`stderr`**) et les opérateurs **`|`**, **`>`**, **`&&`** permettent de composer des pipelines puissants.
- Un bon script CLI sépare strictement données (`stdout`), diagnostics (`stderr`) et signale son statut via un **code de retour**.
- La prudence sur `rm`, les guillemets autour des chemins et le refus de `sudo pip` évitent les incidents les plus coûteux.

---

## Références

- William Shotts, *The Linux Command Line* (No Starch Press, édition en ligne sur `linuxcommand.org`).
- MIT CSAIL, *The Missing Semester of Your CS Education* — Leçons 1 et 2 (« Course overview + the shell » et « Shell Tools and Scripting », `missing.csail.mit.edu`).
- Documentation officielle Python 3 : module [`argparse`](https://docs.python.org/3/library/argparse.html) et [`sys`](https://docs.python.org/3/library/sys.html).
