# 3.26. Lire et écrire des fichiers texte avec le gestionnaire de contexte (`with`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3E : Fichiers et erreurs
- **Point du sommaire** : `3.26. Lire et écrire des fichiers texte avec le gestionnaire de contexte (with)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Ouvrir un fichier sur un ordinateur revient à emprunter une ressource gérée par le système d'exploitation (un **descripteur de fichier**). Tant que votre programme garde le fichier ouvert, le système maintient un verrou ou un tampon en mémoire (*buffer*) ; si vous oubliez de le fermer — ou si une erreur interrompt le programme avant la ligne `close()` — des données écrites peuvent rester bloquées dans le tampon et être perdues, ou le système peut finir par refuser d'ouvrir de nouveaux fichiers (*Too many open files*).

Le **gestionnaire de contexte (`with`)** agit comme une garantie automatique : dès que l'exécution quitte le bloc `with` (normalement ou à cause d'une exception), Python ferme le fichier proprement pour vous. En ingénierie, ouvrir un fichier sans `with` est considéré comme un défaut de code.

---

## 2. Explication structurée

### Syntaxe de base et fonctionnement de `with`

```python
with open(chemin, mode="r", encoding="utf-8") as f:
    contenu = f.read()
# Ici, f.closed vaut toujours True
```

Sous le capot (PEP 343), `with` repose sur deux méthodes spéciales de l'objet fichier :
1. `__enter__()` : appelée à l'entrée du bloc, renvoie l'objet fichier lié à la variable après `as`.
2. `__exit__()` : appelée **systématiquement** à la sortie du bloc, même si une exception est levée, pour vider les tampons (*flush*) et fermer le fichier (`f.close()`).

### Les modes d'ouverture essentiels

| Mode | Signification | Comportement si le fichier existe | Comportement s'il n'existe pas |
| :--- | :--- | :--- | :--- |
| `"r"` | Lecture (*read*, défaut) | Lit depuis le début | Lève `FileNotFoundError` |
| `"w"` | Écriture (*write*) | **Écrase tout le contenu existant** | Crée le fichier |
| `"a"` | Ajout (*append*) | Écrit à la fin du fichier | Crée le fichier |
| `"x"` | Création exclusive | Lève `FileExistsError` | Crée le fichier |
| `"rb"` / `"wb"` | Lecture / écriture binaire | Pour images, poids de modèles, archives | Pas de paramètre `encoding` |

> **Bon réflexe** : pour des résultats d'expériences ML qu'on ne veut jamais écraser par erreur, le mode `"x"` ou un nom de fichier horodaté évite de détruire plusieurs heures de calcul.

### L'encodage `encoding="utf-8"` : obligatoire en pratique

Un fichier sur disque ne stocke que des octets. Pour les traduire en caractères (lettres accentuées `é`, `à`, symboles `°C`, `μ`), Python utilise un **encodage**. Si vous omettez `encoding="utf-8"`, Python choisit l'encodage par défaut du système d'exploitation (souvent UTF-8 sur Linux/macOS, mais historiquement `cp1252` sur certains environnements Windows). Résultat : le même code fonctionne chez vous et lève `UnicodeDecodeError` ou corrompt les accents sur une autre machine. Spécifier explicitement `encoding="utf-8"` élimine toute ambiguïté.

### Choisir la bonne méthode de lecture (mémoire vs simplicité)

| Méthode | Ce qu'elle renvoie | Coût mémoire | Quand l'utiliser |
| :--- | :--- | :--- | :--- |
| `f.read()` | Une seule `str` avec tout le fichier | $O(\text{taille du fichier})$ | Petits fichiers de config ou prompts |
| `f.readlines()` | `list[str]` de toutes les lignes | $O(\text{taille du fichier})$ | Rarement utile (préférer l'itération) |
| `for line in f:` | Une ligne (`str`) à la fois | **$O(1)$ (une ligne en RAM)** | **Logs, gros corpus NLP, fichiers CSV de plusieurs Go** |
| `path.read_text(encoding="utf-8")` | `str` complète (via `pathlib`) | $O(\text{taille du fichier})$ | Lecture concise de petits fichiers |

### Les sauts de ligne (`\n`)

- Lors de la lecture ligne par ligne (`for line in f:`), chaque `line` conserve son caractère de fin de ligne `\n`. Utilisez `line.strip()` ou `line.rstrip("\r\n")` pour le retirer.
- Lors de l'écriture, `f.write(...)` n'ajoute **pas** de saut de ligne automatiquement : il faut inclure `"\n"` explicitement.

---

## 3. Pratique / Code

Cet exemple simule un journal d'entraînement ML : écriture initiale (`"w"`), ajout d'une nouvelle époque (`"a"`), lecture complète via `Path.read_text`, puis recherche de la meilleure perte en *streaming* ligne par ligne.

Le fichier exécutable se trouve dans [`exercises/text_files_demo.py`](exercises/text_files_demo.py).

```python
from pathlib import Path
import tempfile


def write_training_log(log_path: Path, epochs: list[tuple[int, float]]) -> None:
    """Écrit un journal d'entraînement initial (mode 'w' : écrase si existant)."""
    with open(log_path, mode="w", encoding="utf-8") as file:
        file.write("epoch,loss\n")
        for epoch, loss in epochs:
            file.write(f"{epoch},{loss:.4f}\n")


def append_training_log(log_path: Path, epoch: int, loss: float) -> None:
    """Ajoute une ligne à la fin du journal (mode 'a' : ajout)."""
    with open(log_path, mode="a", encoding="utf-8") as file:
        file.write(f"{epoch},{loss:.4f}\n")


def compute_best_loss_streaming(log_path: Path) -> tuple[int, float]:
    """Lit le fichier ligne par ligne (sans tout charger en mémoire)."""
    best_epoch = -1
    best_loss = float("inf")

    with open(log_path, mode="r", encoding="utf-8") as file:
        header = next(file)  # Ignore la ligne d'en-tête
        _ = header
        for line in file:
            clean_line = line.strip()
            if not clean_line:
                continue
            epoch_str, loss_str = clean_line.split(",")
            epoch = int(epoch_str)
            loss = float(loss_str)
            if loss < best_loss:
                best_epoch = epoch
                best_loss = loss

    print(f"Fichier fermé après le bloc `with` ? {file.closed}")
    return best_epoch, best_loss


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        log_file = Path(tmp_dir) / "training_log.txt"

        write_training_log(log_file, [(1, 0.8542), (2, 0.5120)])
        append_training_log(log_file, epoch=3, loss=0.3895)

        print("Contenu complet du fichier :")
        print(log_file.read_text(encoding="utf-8").strip())

        best_epoch, best_loss = compute_best_loss_streaming(log_file)
        print(f"Meilleure perte : {best_loss:.4f} (époque {best_epoch})")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/26_text_files_and_with/exercises/text_files_demo.py"
```

Sortie réelle vérifiée :

```text
Contenu complet du fichier :
epoch,loss
1,0.8542
2,0.5120
3,0.3895
Fichier fermé après le bloc `with` ? True
Meilleure perte : 0.3895 (époque 3)
```

**Ce que cet exemple montre :**
- Après la sortie du bloc `with`, `file.closed` vaut bien `True` sans appel manuel à `file.close()`.
- La boucle `for line in file:` traite le fichier en flux continu : elle fonctionnerait tout aussi bien sur un journal de 10 millions de lignes sans saturer la mémoire vive.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Ouvrir un fichier sans `with`** (`f = open(...)`) | Si une exception survient avant `f.close()`, le fichier reste ouvert et le tampon d'écriture peut ne pas être vidé. | Utiliser systématiquement `with open(...) as f:` (ou `Path.read_text` / `Path.write_text` pour les petits fichiers). |
| **Omettre `encoding="utf-8"`** | Dépend de la locale du système : risque de `UnicodeDecodeError` ou de caractères corrompus sur un autre OS. | Toujours passer `encoding="utf-8"` lors de l'ouverture de fichiers texte. |
| **Utiliser `f.read()` ou `f.readlines()` sur un gros fichier** | Charge l'intégralité du fichier en RAM et peut provoquer un `MemoryError` (OOM). | Itérer directement sur l'objet fichier (`for line in f:`) pour traiter en *streaming*. |
| **Ouvrir en mode `"w"` par inadvertance** | Tronque immédiatement le fichier à 0 octet dès l'ouverture, effaçant l'existant sans confirmation. | Utiliser `"a"` pour ajouter, `"x"` pour interdire l'écrasement, ou vérifier `path.exists()` au préalable. |
| **Oublier de nettoyer `\n` en fin de ligne** | Des comparaisons ou conversions (`"cat\n" == "cat"`) échouent silencieusement. | Appliquer `line.rstrip("\r\n")` ou `line.strip()` selon que les espaces en bord de ligne comptent ou non. |

---

## 5. Vérification

### Questions de compréhension

1. Que se passe-t-il si une exception (`ValueError`, par exemple) est levée au milieu d'un bloc `with open(...) as f:` ? Le fichier est-il fermé ?
2. Quelle différence existe-t-il entre `for line in f:` et `for line in f.readlines():` sur un fichier texte de 4 Go ?
3. Pourquoi le mode `"w"` est-il plus dangereux que le mode `"x"` lorsqu'on sauvegarde les résultats d'un entraînement long ?

### Mini-exercice pratique

Modifie [`exercises/text_files_demo.py`](exercises/text_files_demo.py) pour ajouter une fonction `filter_epochs_below(log_path: Path, output_path: Path, threshold: float) -> int` qui :
- lit `log_path` ligne par ligne en *streaming*,
- écrit dans `output_path` (en UTF-8) l'en-tête ainsi que uniquement les époques dont `loss < threshold`,
- retourne le nombre d'époques retenues (vérifie avec `threshold=0.6` : la fonction doit retourner `2`).

---

## 6. À retenir

- Utilisez toujours **`with open(..., encoding="utf-8") as f:`** pour garantir la fermeture automatique du fichier, même en cas d'erreur.
- Spécifiez explicitement **`encoding="utf-8"`** pour rendre vos scripts portables entre systèmes d'exploitation.
- Maîtrisez les modes principaux : `"r"` (lecture), `"w"` (écriture avec écrasement), `"a"` (ajout), `"x"` (création exclusive) et `"rb"`/`"wb"` (binaire).
- Pour les fichiers volumineux (logs, corpus texte), itérez directement avec **`for line in f:`** afin de garder une empreinte mémoire constante.
- Pour les petits fichiers texte, `Path.read_text(encoding="utf-8")` et `Path.write_text(..., encoding="utf-8")` offrent une syntaxe concise et sûre.

---

## Références

- Documentation officielle Python — *Reading and Writing Files* : https://docs.python.org/3/tutorial/inputoutput.html#reading-and-writing-files
- Documentation officielle Python — Fonction intégrée `open()` : https://docs.python.org/3/library/functions.html#open
- PEP 343 — *The "with" Statement* : https://peps.python.org/pep-0343/
