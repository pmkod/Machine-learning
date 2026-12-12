# 3.41. Projets intermédiaires (analyseur de fichiers CSV/JSON, carnet de contacts en POO, script d'automatisation)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3G/3H : Qualité et Projets
- **Point du sommaire** : `3.41. Projets intermédiaires (analyseur de fichiers CSV/JSON, carnet de contacts en POO, script d'automatisation)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Les mini-projets débutants vivent uniquement en mémoire vive : dès que le programme s'arrête, toutes les données disparaissent. Dans la réalité d'un développeur ou d'un ingénieur Machine Learning, les scripts interagissent constamment avec le **système de fichiers** : lire des jeux de données CSV, sauvegarder des configurations ou des rapports en JSON, structurer des objets métier réutilisables et automatiser des tâches répétitives sur des centaines de fichiers.

Ces trois projets intermédiaires marquent la transition vers un Python « prêt pour la production » :
1. **Analyseur de fichiers CSV/JSON** : ingérer des données tabulaires, calculer des agrégats et exporter un rapport structuré (mini-pipeline ETL).
2. **Carnet de contacts en POO** : encapsuler des règles métier dans une classe et assurer la **persistance** (sauvegarde et rechargement sur disque en JSON).
3. **Script d'automatisation** : parcourir et organiser un dossier de fichiers avec `pathlib` de façon sûre, reproductible et portable entre systèmes d'exploitation.

---

## 2. Explication structurée

### Les modules standard incontournables pour ces projets

Sans même installer de bibliothèque tierce, la bibliothèque standard de Python couvre déjà la majorité des besoins d'ingénierie de données et d'automatisation :

| Module standard | Rôle principal | Bonne pratique clé |
| :--- | :--- | :--- |
| **`pathlib.Path`** | Manipulation moderne et portable des chemins de fichiers | Remplace `os.path.join` ; utiliser `path / "fichier.csv"`, `.suffix`, `.mkdir(exist_ok=True)`. |
| **`csv`** | Lecture/écriture fiable de fichiers CSV (`DictReader`, `DictWriter`) | Toujours ouvrir avec `encoding="utf-8", newline=""` pour éviter les bugs de fin de ligne. |
| **`json`** | Sérialisation / désérialisation de données structurées | Utiliser `indent=2, ensure_ascii=False` pour des fichiers lisibles et compatibles avec les accents. |
| **`dataclasses`** | Modélisation concise d'entités métier (`@dataclass`, `asdict`) | Sépare clairement le modèle de données de la logique de stockage. |
| **`tempfile`** | Création de dossiers temporaires isolés (`TemporaryDirectory`) | Idéal pour tester des scripts d'automatisation sans risquer de modifier de vrais fichiers. |

### Architecture et flux de données

Un script intermédiaire propre suit généralement un flux **Entrée → Validation / Transformation → Sortie**, avec des fonctions dédiées à chaque étape :

```text
[ Fichier CSV / Dossier ]
          |
          v  (1. Lecture & validation : csv.DictReader / Path.iterdir)
[ Objets Python typés ]
          |
          v  (2. Logique métier : agrégation, recherche, règles de classement)
[ Rapport JSON / Arborescence organisée ]
```

Pour un **script d'automatisation** qui déplace, renomme ou supprime des fichiers, un réflexe d'ingénieur fondamental consiste à prévoir un paramètre **`dry_run: bool = False`** : en mode `dry_run=True`, le script calcule et affiche exactement ce qu'il *ferait*, sans toucher au disque.

---

## 3. Pratique / Code

Le script [`exercises/intermediate_projects_demo.py`](exercises/intermediate_projects_demo.py) regroupe une implémentation complète et autonome des trois projets (exécutée dans un `tempfile.TemporaryDirectory` afin de ne laisser aucun fichier temporaire dans le projet).

```python
def analyze_experiments_csv(csv_path: Path, report_json_path: Path) -> dict[str, object]:
    """Lit un CSV d'expériences ML et exporte un résumé statistique en JSON."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("Le fichier CSV est vide.")

    f1_scores = [float(r["f1_score"]) for r in rows]
    best_row = max(rows, key=lambda r: float(r["f1_score"]))

    report: dict[str, object] = {
        "total_runs": len(rows),
        "mean_f1": round(sum(f1_scores) / len(f1_scores), 4),
        "best_model": best_row["model"],
        "best_f1": float(best_row["f1_score"]),
    }
    report_json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return report
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/41_intermediate_projects/exercises/intermediate_projects_demo.py"
```

Sortie observée :

```text
=== 1. Analyseur CSV -> JSON ===
{"total_runs": 3, "mean_f1": 0.8633, "best_model": "gradient_boosting", "best_f1": 0.91}

=== 2. Carnet de contacts POO ===
Contacts rechargés correspondant à 'ml' : ['Alice Martin']

=== 3. Script d'automatisation ===
datasets/ -> ['metrics.json', 'train.csv']
logs/ -> ['run.log']
other/ -> ['notes.md']
scripts/ -> ['train.py']
```

**Ce que cet exemple montre :**
- L'**analyseur CSV → JSON** reproduit le schéma d'un vrai script d'analyse d'expériences ML (lecture structurée, conversion explicite des types numériques, export JSON reproductible).
- Le **carnet de contacts POO** encapsule la normalisation des clés (`email.lower().strip()`), la validation, la recherche insensible à la casse et la sérialisation/désérialisation (`save_json` / `load_json`).
- Le **script d'automatisation** classe automatiquement les fichiers par extension avec `pathlib` et supporte un mode `dry_run`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Parser un CSV avec `line.split(",")`** | Casse immédiatement dès qu'un champ contient une virgule entre guillemets (`"Paris, France"`). | Toujours utiliser le module standard `csv` (`csv.DictReader` / `csv.reader`) ou `pandas` pour les gros volumes. |
| **Oublier de convertir les valeurs lues d'un CSV** | `csv.DictReader` renvoie toutes les colonnes en `str` : `"0.91" > "0.100"` ou `"10" < "2"` donnent des résultats faux ! | Convertir explicitement en `int` / `float` dès la lecture et gérer les valeurs manquantes. |
| **Concaténer des chemins avec `+ "/"`** | Non portable entre Windows (`\`) et macOS/Linux (`/`), et source d'erreurs sur les doubles slashs. | Utiliser `pathlib.Path` et l'opérateur `/` (`workspace / "inbox" / "train.csv"`). |
| **Tester un script de déplacement/suppression sur de vrais dossiers** | Une erreur de condition peut détruire ou déplacer des fichiers importants de façon irréversible. | Implémenter un mode `dry_run=True` et tester d'abord dans un `tempfile.TemporaryDirectory`. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi `csv.DictReader` est-il généralement préférable à `line.split(",")` pour lire un fichier CSV ?
2. Dans `ContactBook`, pourquoi stocke-t-on les contacts dans un dictionnaire indexé par `email.lower().strip()` plutôt que dans une simple liste ?
3. Quel est l'intérêt d'un paramètre `dry_run` dans un script d'automatisation qui modifie le système de fichiers ?

### Mini-exercice pratique

En t'appuyant sur [`exercises/intermediate_projects_demo.py`](exercises/intermediate_projects_demo.py) :
1. Dans `analyze_experiments_csv`, ajoute au rapport JSON les clés `"min_f1"` et `"max_f1"` ainsi que la gestion d'une ligne contenant un `f1_score` manquant ou non numérique (ignorer la ligne et compter le nombre de lignes ignorées dans `"skipped_rows"`).
2. Dans `ContactBook`, ajoute une méthode `remove(email: str) -> None` qui supprime un contact (insensible à la casse) et lève `KeyError` s'il est absent.
3. Dans `organize_directory`, gère le cas d'un conflit de nom si un fichier du même nom existe déjà dans le dossier cible (par exemple en levant `FileExistsError` ou en ajoutant un suffixe).

---

## 6. À retenir

- La bibliothèque standard Python (`pathlib`, `csv`, `json`, `dataclasses`, `tempfile`) suffit pour construire des outils d'ingénierie robustes et portables.
- Toujours spécifier `encoding="utf-8"` lors des lectures/écritures de fichiers texte et convertir explicitement les types numériques issus de fichiers CSV.
- En POO, combiner `@dataclass` pour les données et une classe gestionnaire pour les invariants et la persistance (`save_json` / `load_json`) produit un code clair et testable.
- Tout script d'automatisation touchant au disque doit être testé en environnement isolé (`TemporaryDirectory`) et proposer un mode `dry_run`.
- Avec la maîtrise de ces projets, vous disposez des fondations Python solides nécessaires pour aborder les bibliothèques scientifiques (NumPy, pandas) et les pipelines de Machine Learning.

---

## Références

- Documentation officielle Python — Module `pathlib` (*Object-oriented filesystem paths*).
- Documentation officielle Python — Module `csv` (*CSV File Reading and Writing*).
- Documentation officielle Python — Module `json` (*JSON encoder and decoder*).
- Documentation officielle Python — Module `tempfile` (*Generate temporary files and directories*).
