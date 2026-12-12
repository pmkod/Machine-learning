# 3.27. Manipuler les formats de données courants en Python pur (`CSV` et `JSON`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3E : Fichiers et erreurs
- **Point du sommaire** : `3.27. Manipuler les formats de données courants en Python pur (CSV et JSON)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Avant même d'utiliser `pandas` ou des formats binaires comme Parquet, un ingénieur ML croise deux formats texte omniprésents :
- **CSV (*Comma-Separated Values*)** pour les données **tabulaires** (lignes et colonnes : datasets simples, exports SQL, tableaux de métriques) ;
- **JSON (*JavaScript Object Notation*)** pour les données **hiérarchiques ou semi-structurées** (fichiers de configuration d'hyperparamètres, métadonnées d'expériences, réponses d'API de modèles).

On pourrait être tenté de lire un CSV avec `line.split(",")` ou de construire un JSON par concaténation de chaînes. C'est un piège classique : dès qu'une valeur texte contient une virgule (`"Paris, France"`), des guillemets ou un retour à la ligne, `split(",")` découpe au mauvais endroit et corrompt vos colonnes. Les modules standards **`csv`** et **`json`** gèrent exactement ces règles de formatage et d'échappement, sans aucune dépendance externe.

---

## 2. Explication structurée

### Quand choisir CSV vs JSON ?

| Critère | CSV (`import csv`) | JSON (`import json`) |
| :--- | :--- | :--- |
| **Structure** | Plate (tableau 2D : lignes × colonnes) | Arborescente (objets imbriqués, listes) |
| **Types conservés** | **Aucun** : tout est lu comme `str` | `dict`, `list`, `str`, `int`, `float`, `bool`, `None` |
| **Cas d'usage ML** | Datasets tabulaires simples, logs tabulaires | Configs d'entraînement, rapports de métriques, APIs REST |
| **Limites** | Pas de typage natif, mauvais pour les données imbriquées | Plus verbeux que CSV sur des millions de lignes uniformes |

### Manipuler des fichiers CSV avec le module `csv`

Le module `csv` propose deux paires d'outils :
- `csv.reader` / `csv.writer` : chaque ligne est une **liste** (`row[0]`, `row[1]`). Fragile si l'ordre des colonnes change.
- **`csv.DictReader` / `csv.DictWriter`** (recommandé) : chaque ligne est un **dictionnaire** indexé par le nom de colonne (`row["f1_score"]`). Le code reste lisible et robuste.

Deux règles indispensables avec `csv` :
1. Toujours ouvrir le fichier avec **`newline=""`** : `open(path, "r", encoding="utf-8", newline="")`. Le module `csv` gère lui-même les fins de ligne ; sans `newline=""`, Windows écrit des lignes vides intercalées lors de l'écriture et les champs multilignes sont mal lus.
2. **Convertir explicitement les types** après lecture : `csv.DictReader` renvoie systématiquement des chaînes (`"0.874"` et non `0.874`). Il faut convertir avec `int(...)`, `float(...)`, etc.

### Manipuler des données JSON avec le module `json`

La bibliothèque standard fournit quatre fonctions symétriques selon qu'on manipule un **fichier** ou une **chaîne (`s` pour *string*)** :

| Direction | Fichier (flux `open(...)`) | Chaîne de caractères (`str`) |
| :--- | :--- | :--- |
| **Python → JSON** (sérialisation) | `json.dump(obj, f)` | `json.dumps(obj)` |
| **JSON → Python** (désérialisation) | `json.load(f)` | `json.loads(text)` |

Correspondance des types lors de la conversion :

```text
Python dict  <--> JSON object { ... }
Python list  <--> JSON array  [ ... ]
Python str   <--> JSON string "..."
Python int   <--> JSON number
Python float <--> JSON number
Python bool  <--> JSON true / false
Python None  <--> JSON null
```

Options utiles pour un JSON propre et lisible :
- `indent=2` : indente le fichier pour qu'un humain (et `git diff`) puisse le lire facilement ;
- `ensure_ascii=False` : conserve les caractères UTF-8 (`é`, `à`) au lieu de les échapper en `\u00e9` ;
- `sort_keys=True` : trie les clés alphabétiquement pour produire des fichiers déterministes.

---

## 3. Pratique / Code

Cet exemple enregistre une table d'expériences ML en CSV, la recharge en convertissant les types numériques, puis exporte un résumé structuré en JSON et le relit.

Le fichier exécutable se trouve dans [`exercises/csv_json_demo.py`](exercises/csv_json_demo.py).

```python
import csv
import json
from pathlib import Path
import tempfile


def save_experiments_csv(csv_path: Path, rows: list[dict[str, object]]) -> None:
    """Enregistre une liste d'expériences dans un fichier CSV."""
    fieldnames = ["run_id", "model", "f1_score", "train_seconds"]
    with open(csv_path, mode="w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_experiments_csv(csv_path: Path) -> list[dict[str, object]]:
    """Charge un CSV et convertit explicitement les colonnes numériques."""
    parsed_rows: list[dict[str, object]] = []
    with open(csv_path, mode="r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            parsed_rows.append(
                {
                    "run_id": int(row["run_id"]),
                    "model": row["model"],
                    "f1_score": float(row["f1_score"]),
                    "train_seconds": float(row["train_seconds"]),
                }
            )
    return parsed_rows


def export_summary_json(json_path: Path, experiments: list[dict[str, object]]) -> None:
    """Calcule un résumé et l'enregistre au format JSON lisible."""
    best_run = max(experiments, key=lambda item: float(item["f1_score"]))
    mean_f1 = sum(float(item["f1_score"]) for item in experiments) / len(experiments)

    summary = {
        "total_runs": len(experiments),
        "mean_f1": round(mean_f1, 4),
        "best_run": best_run,
        "notes": "Évaluation sur le jeu de validation",
    }

    with open(json_path, mode="w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    sample_runs = [
        {"run_id": 1, "model": "logistic_regression", "f1_score": 0.812, "train_seconds": 1.4},
        {"run_id": 2, "model": "random_forest", "f1_score": 0.874, "train_seconds": 8.9},
        {"run_id": 3, "model": "gradient_boosting", "f1_score": 0.891, "train_seconds": 14.2},
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)
        csv_file = root / "experiments.csv"
        json_file = root / "summary.json"

        save_experiments_csv(csv_file, sample_runs)
        loaded_runs = load_experiments_csv(csv_file)
        print(f"Expériences chargées depuis CSV : {len(loaded_runs)}")
        print(f"Type de f1_score après conversion : {type(loaded_runs[0]['f1_score']).__name__}")

        export_summary_json(json_file, loaded_runs)
        with open(json_file, mode="r", encoding="utf-8") as file:
            summary_loaded = json.load(file)

        print("\nRésumé relu depuis JSON :")
        print(json.dumps(summary_loaded, indent=2, ensure_ascii=False))
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/27_csv_and_json/exercises/csv_json_demo.py"
```

Sortie réelle vérifiée :

```text
Expériences chargées depuis CSV : 3
Type de f1_score après conversion : float

Résumé relu depuis JSON :
{
  "total_runs": 3,
  "mean_f1": 0.859,
  "best_run": {
    "run_id": 3,
    "model": "gradient_boosting",
    "f1_score": 0.891,
    "train_seconds": 14.2
  },
  "notes": "Évaluation sur le jeu de validation"
}
```

**Ce que cet exemple montre :**
- La séparation claire entre **couche d'E/S** (lecture/écriture CSV et JSON) et **données typées** en mémoire.
- `best_run` est un dictionnaire imbriqué dans `summary` : JSON préserve directement cette hiérarchie ainsi que les types `int` et `float`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Découper un CSV avec `line.split(",")`** | Casse dès qu'un champ contient une virgule entre guillemets (`"Lyon, FR"`) ou un saut de ligne. | Toujours utiliser le module standard `csv` (`DictReader` / `DictWriter`). |
| **Oublier `newline=""` avec `csv`** | Produit des lignes blanches en double sous Windows et perturbe les champs multilignes. | Toujours écrire `open(path, ..., encoding="utf-8", newline="")` pour un CSV. |
| **Oublier que CSV renvoie uniquement des `str`** | `"0.9" > "0.10"` ou `"10" < "2"` donnent des comparaisons lexicographiques fausses, et `"1" + "2"` donne `"12"`. | Convertir explicitement chaque colonne numérique (`int`, `float`) dès le chargement. |
| **Sérialiser en JSON des types non supportés** (`Path`, `set`, `datetime`) | Lève `TypeError: Object of type ... is not JSON serializable`. | Convertir ces objets explicitement (`str(path)`, `list(mon_set)`, `.isoformat()`) avant `json.dump`. |
| **Confondre `json.load` et `json.loads`** | Passer un chemin ou une `str` à `json.load` lève `AttributeError` ; passer un fichier à `json.loads` lève `TypeError`. | Retenir le mnémotechnique : le **`s`** final (`loads` / `dumps`) signifie **string**. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi `csv.DictReader` est-il généralement préférable à `csv.reader` dans un pipeline de données ?
2. Si un fichier CSV français utilise le point-virgule `;` comme séparateur au lieu de la virgule `,`, quel argument passer à `csv.DictReader` ?
3. Que se passe-t-il si l'on tente de sérialiser un dictionnaire Python dont les clés sont des entiers (`{1: "a", 2: "b"}`) avec `json.dumps`, puis de le relire avec `json.loads` ?

### Mini-exercice pratique

Modifie [`exercises/csv_json_demo.py`](exercises/csv_json_demo.py) pour :
1. Ajouter une expérience contenant une virgule dans une nouvelle colonne `"comment"` (par exemple `"modèle rapide, baseline"`).
2. Vérifier que le CSV écrit et relu par `csv.DictWriter` / `csv.DictReader` préserve intacte cette chaîne malgré la virgule.
3. Ajouter dans `summary.json` une clé `"fast_models"` listant les noms des modèles entraînés en moins de 10 secondes.

---

## 6. À retenir

- **CSV** convient aux données tabulaires plates ; **JSON** convient aux structures imbriquées et aux fichiers de configuration.
- Ne parsez jamais un CSV à la main avec `split(",")` : utilisez **`csv.DictReader`** et **`csv.DictWriter`** avec **`newline=""`** et **`encoding="utf-8"`**.
- Toutes les valeurs lues depuis un CSV sont des **`str`** : convertissez explicitement les nombres et booléens.
- Retenez les 4 fonctions JSON : `load`/`dump` pour les fichiers, `loads`/`dumps` pour les chaînes (`s` = *string*).
- Utilisez `indent=2` et `ensure_ascii=False` pour produire des fichiers JSON lisibles et propres dans Git.

---

## Références

- Documentation officielle Python — Module `csv` (*CSV File Reading and Writing*) : https://docs.python.org/3/library/csv.html
- Documentation officielle Python — Module `json` (*JSON encoder and decoder*) : https://docs.python.org/3/library/json.html
- RFC 4180 (*Common Format and MIME Type for Comma-Separated Values (CSV) Files*) et RFC 8259 (*The JavaScript Object Notation (JSON) Data Interchange Format*).
