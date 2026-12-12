# 3.25. Chemins et système de fichiers avec `pathlib`

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3E : Fichiers et erreurs
- **Point du sommaire** : `3.25. Chemins et système de fichiers avec pathlib` (`sources/table_of_contents.md`)

---

## 1. Intuition

Tout projet de Machine Learning manipule des dizaines de fichiers : jeux de données bruts (`data/raw/train.csv`), données transformées (`data/processed/features.parquet`), poids de modèles sauvegardés (`models/exp_01/weights.pt`) ou rapports de métriques.

La tentation d'un débutant est de construire ces chemins en concaténant des chaînes de caractères : `"data/" + folder + "/" + filename`. Cette approche est fragile : Windows utilise des antislashs (`\`), Linux et macOS utilisent des slashs (`/`), un double slash ou un séparateur oublié casse le chemin, et extraire le nom du fichier ou son extension demande des découpages manuels sujets aux bugs.

Le module standard **`pathlib`** (introduit dans Python 3.4 par la PEP 428) résout ce problème en représentant un chemin non plus comme une simple chaîne de caractères, mais comme un **objet `Path`**. Cet objet connaît le système d'exploitation, s'assemble naturellement avec l'opérateur `/` et fournit des méthodes propres pour inspecter, créer ou parcourir dossiers et fichiers.

---

## 2. Explication structurée

### Pourquoi `pathlib` plutôt que `os.path` ?

Historiquement, Python proposait `os.path` (`os.path.join`, `os.path.basename`, `os.path.exists`) et `glob`. Ces fonctions fonctionnent toujours, mais imposent d'imbriquer des appels sur des chaînes brutes (`os.path.splitext(os.path.basename(p))[0]`).

Avec `pathlib`, les opérations se lisent de gauche à droite, de façon déclarative et orientée objet :

```text
Chemin chaîne (fragile)  : "data" + "/" + "raw" + "/" + "train.csv"
Chemin pathlib (robuste) : Path("data") / "raw" / "train.csv"
```

### Anatomie d'un objet `Path`

Pour un chemin `p = Path("/projets/ml/data/raw/train.csv")` :

| Attribut / Méthode | Valeur retournée | Rôle |
| :--- | :--- | :--- |
| `p.name` | `'train.csv'` | Nom complet du fichier (avec extension) |
| `p.stem` | `'train'` | Nom sans la dernière extension |
| `p.suffix` | `'.csv'` | Dernière extension (ou `''` si absente) |
| `p.suffixes` | `['.csv']` | Liste de toutes les extensions (utile pour `.tar.gz`) |
| `p.parent` | `Path('/projets/ml/data/raw')` | Dossier parent direct (`p.parents[1]` pour remonter plus haut) |
| `p.parts` | `('/', 'projets', 'ml', 'data', 'raw', 'train.csv')` | Tuple des composants du chemin |
| `p.with_suffix('.parquet')` | `Path('/projets/ml/data/raw/train.parquet')` | Nouveau `Path` avec extension modifiée (ne touche pas au disque) |
| `p.resolve()` | Chemin absolu canonique | Résout `.`, `..` et les liens symboliques |

### Chemin relatif vs chemin absolu

- **Chemin relatif** (`Path("data/raw/train.csv")`) : interprété par rapport au **répertoire de travail courant** (`Path.cwd()`). Il est portable entre machines si on le construit depuis la racine du projet.
- **Chemin absolu** (`Path("/Users/alice/ml/data/raw/train.csv")`) : part de la racine du système de fichiers. **Ne jamais coder en dur un chemin absolu personnel dans un script** : un collègue ou un serveur d'entraînement ne pourra pas l'exécuter.
- **Astuce d'ingénieur** : dans un script Python, `Path(__file__).resolve().parent` donne le dossier contenant le script lui-même, indépendamment du dossier depuis lequel l'utilisateur lance `python3`.

### Opérations courantes sur le système de fichiers

| Opération | Syntaxe `pathlib` | Remarque |
| :--- | :--- | :--- |
| Tester l'existence | `p.exists()`, `p.is_file()`, `p.is_dir()` | Distinction explicite fichier / dossier |
| Créer un dossier | `d.mkdir(parents=True, exist_ok=True)` | Crée les parents manquants et n'échoue pas si déjà présent |
| Lister un dossier | `d.iterdir()` | Itérateur sur les entrées directes (non récursif) |
| Rechercher par motif | `d.glob("*.csv")` | Dans `d` uniquement |
| Rechercher récursivement | `d.rglob("*.csv")` | Dans `d` et tous ses sous-dossiers |
| Supprimer un fichier | `p.unlink(missing_ok=True)` | Supprime le fichier (`rmdir()` pour un dossier vide) |
| Renommer / déplacer | `p.rename(target)` | Déplace ou renomme sur le même système de fichiers |

---

## 3. Pratique / Code

L'exemple suivant crée une arborescence typique de projet ML dans un dossier temporaire (pour ne laisser aucun fichier résiduel), inspecte un chemin, calcule une cible `.parquet` et recense récursivement tous les `.csv`.

Le fichier exécutable se trouve dans [`exercises/pathlib_demo.py`](exercises/pathlib_demo.py).

```python
from pathlib import Path
import tempfile


def setup_mock_ml_project(root: Path) -> None:
    """Crée une arborescence minimale de projet ML dans `root`."""
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    models_dir = root / "models" / "exp_01"

    for directory in (raw_dir, processed_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    (raw_dir / "train.csv").write_text("x,y\n1.0,2.0\n", encoding="utf-8")
    (raw_dir / "test.csv").write_text("x,y\n3.0,6.0\n", encoding="utf-8")
    (processed_dir / "features.csv").write_text("x_scaled,y\n0.5,2.0\n", encoding="utf-8")
    (models_dir / "metrics.json").write_text('{"rmse": 0.42}\n', encoding="utf-8")


def inspect_path(file_path: Path, project_root: Path) -> None:
    """Affiche les principales propriétés d'un objet Path."""
    rel = file_path.relative_to(project_root)
    print(f"Chemin relatif : {rel.as_posix()}")
    print(f"  - name   : {file_path.name}")
    print(f"  - stem   : {file_path.stem}")
    print(f"  - suffix : {file_path.suffix}")
    print(f"  - parent : {file_path.parent.name}")
    print(f"  - exists : {file_path.exists()} | is_file : {file_path.is_file()}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        project_root = Path(tmp_dir)
        setup_mock_ml_project(project_root)

        train_file = project_root / "data" / "raw" / "train.csv"
        inspect_path(train_file, project_root)

        parquet_target = train_file.with_suffix(".parquet")
        print(f"Cible convertie : {parquet_target.relative_to(project_root).as_posix()}")

        csv_files = sorted(project_root.rglob("*.csv"))
        print(f"\nFichiers CSV trouvés ({len(csv_files)}) :")
        for path in csv_files:
            print(f"  - {path.relative_to(project_root).as_posix()}")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/25_pathlib/exercises/pathlib_demo.py"
```

Sortie réelle vérifiée :

```text
Chemin relatif : data/raw/train.csv
  - name   : train.csv
  - stem   : train
  - suffix : .csv
  - parent : raw
  - exists : True | is_file : True
Cible convertie : data/raw/train.parquet

Fichiers CSV trouvés (3) :
  - data/processed/features.csv
  - data/raw/test.csv
  - data/raw/train.csv
```

**Ce que cet exemple montre :**
- `sorted(project_root.rglob("*.csv"))` trie les résultats : `glob` et `rglob` ne garantissent pas l'ordre sur tous les systèmes de fichiers. En ML, un ordre non déterministe peut changer l'ordre de chargement des lots (*batches*) ou des fichiers d'entraînement et casser la reproductibilité.
- `mkdir(parents=True, exist_ok=True)` rend le script **idempotent** : le relancer deux fois ne provoque pas d'erreur `FileExistsError`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Chemins absolus codés en dur** (`"/Users/moi/..."`) | Le code échoue immédiatement sur une autre machine, en CI ou sur un serveur GPU. | Construire les chemins relativement à une racine configurable (argument CLI, variable d'environnement ou `Path(__file__).resolve().parent`). |
| **Concaténer des chemins avec `+`** (`dir + "/" + name`) | Dépend du séparateur OS et crée facilement des chemins invalides (`data//train.csv` ou `datatrain.csv`). | Toujours utiliser l'opérateur `/` sur des objets `Path` (`base_dir / "raw" / "train.csv"`). |
| **Supposer que `glob()` / `rglob()` renvoie un ordre fixe** | L'ordre dépend du système de fichiers (APFS, ext4, NTFS), ce qui nuit à la reproductibilité. | Envelopper systématiquement le résultat dans `sorted(...)` quand l'ordre importe. |
| **Oublier `parents=True, exist_ok=True` dans `mkdir()`** | Lève `FileNotFoundError` si un dossier parent manque, ou `FileExistsError` lors d'une seconde exécution. | Utiliser `output_dir.mkdir(parents=True, exist_ok=True)` avant d'écrire des artefacts. |
| **Confondre `with_suffix()` et renommage sur disque** | `p.with_suffix(".parquet")` retourne un nouvel objet `Path` en mémoire, mais ne renomme rien sur le disque. | Utiliser `p.rename(p.with_suffix(".parquet"))` si l'objectif est réellement de renommer le fichier existant. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre `Path.cwd()` et `Path(__file__).resolve().parent` ? Dans quel cas l'un est-il préférable à l'autre ?
2. Si `p = Path("archives/dataset.tar.gz")`, que retournent `p.suffix`, `p.suffixes` et `p.stem` ?
3. Pourquoi est-il recommandé d'appeler `sorted()` sur le résultat de `rglob("*.png")` avant de construire un jeu de données d'images ?

### Mini-exercice pratique

Modifie [`exercises/pathlib_demo.py`](exercises/pathlib_demo.py) pour ajouter une fonction `summarize_extensions(root: Path) -> dict[str, int]` qui :
- parcourt récursivement tous les fichiers sous `root` (`rglob("*")`),
- ignore les dossiers (`is_file()`),
- compte combien de fichiers possèdent chaque extension (`path.suffix`),
- affiche le dictionnaire trié par extension (par exemple `{'.csv': 3, '.json': 1}`).

---

## 6. À retenir

- **`pathlib.Path`** est la méthode moderne et standard en Python 3 pour manipuler des chemins de manière portable entre macOS, Linux et Windows.
- L'opérateur **`/`** assemble des segments de chemin proprement (`root / "data" / "train.csv"`).
- Les propriétés `name`, `stem`, `suffix`, `parent` et `parts` évitent tout découpage fragile de chaînes de caractères.
- `mkdir(parents=True, exist_ok=True)` garantit la création idempotente de dossiers de sortie.
- Toujours **trier** les résultats de `iterdir()`, `glob()` et `rglob()` pour préserver la reproductibilité d'un pipeline ML.

---

## Références

- Documentation officielle Python — Module `pathlib` (*Object-oriented filesystem paths*) : https://docs.python.org/3/library/pathlib.html
- PEP 428 — *The pathlib module – object-oriented filesystem paths* : https://peps.python.org/pep-0428/
