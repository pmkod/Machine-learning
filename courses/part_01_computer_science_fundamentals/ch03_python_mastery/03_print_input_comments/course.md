# 3.3. Afficher des résultats (`print`), lire une saisie utilisateur (`input`) et commenter son code

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3A : Premiers pas
- **Point du sommaire** : `3.3. Afficher des résultats (`print`), lire une saisie utilisateur (`input`) et commenter son code` (`sources/table_of_contents.md`)

---

## 1. Intuition

Pour qu'un programme soit utile, il doit pouvoir communiquer dans trois directions :
1. **Vers l'utilisateur** (sortie) : afficher un résultat, un message d'état ou une métrique grâce à `print()`.
2. **Depuis l'utilisateur** (entrée) : poser une question et récupérer une réponse au clavier grâce à `input()`.
3. **Vers les autres développeurs — et votre futur vous** : expliquer les choix techniques dans le code grâce aux **commentaires** (`#`) et aux **docstrings** (`"""..."""`).

Un code est lu beaucoup plus souvent qu'il n'est écrit. Maîtriser des affichages clairs, des saisies bien contrôlées et des commentaires pertinents fait partie des premiers réflexes d'un ingénieur rigoureux.

---

## 2. Explication structurée

### Afficher des résultats avec `print()`

La fonction intégrée `print()` écrit du texte sur la **sortie standard** (`stdout`, généralement votre terminal).

```python
print("Bonjour")                        # Un seul argument
print("Précision :", 0.92, "%")         # Plusieurs arguments séparés par un espace par défaut
```

`print()` accepte plusieurs paramètres nommés très utiles :

| Paramètre | Valeur par défaut | Rôle | Exemple |
| :--- | :--- | :--- | :--- |
| `sep` | `" "` (un espace) | Chaîne insérée entre chaque argument. | `print("train", "val", "test", sep=" / ")` → `train / val / test` |
| `end` | `"\n"` (saut de ligne) | Chaîne ajoutée à la fin de l'affichage. | `print("Chargement", end="... ")` puis `print("OK")` → `Chargement... OK` |

Vous pouvez aussi utiliser `\n` dans une chaîne pour forcer un saut de ligne (par exemple `print("\n--- Résumé ---")`).

### Lire une saisie utilisateur avec `input()`

La fonction `input(message)` affiche le `message` d'invite, met le programme en pause jusqu'à ce que l'utilisateur appuie sur **Entrée**, puis renvoie ce qui a été saisi.

```python
nom = input("Quel est votre prénom ? ")
print("Bienvenue,", nom)
```

**Règle absolue à retenir sur `input()`** :
> `input()` renvoie **toujours** une chaîne de caractères (`str`), même si l'utilisateur tape un nombre comme `10` ou `0.01`.

Si vous voulez faire un calcul arithmétique avec une saisie, vous devez la convertir explicitement avec `int(...)` (entier) ou `float(...)` (nombre décimal) — nous détaillerons ces types et conversions au point `3.5`.

```python
nb_epoques_texte = input("Nombre d'époques : ")  # Ex. "10" (type str)
nb_epoques = int(nb_epoques_texte)               # Devient 10 (type int)
```

Sans cette conversion, `"10" * 2` donnerait `"1010"` (répétition de texte) au lieu de `20` !

### Commenter son code efficacement

Les commentaires sont totalement ignorés par l'interpréteur Python : ils servent uniquement aux humains qui lisent le code.

1. **Commentaire sur une ligne (`#`)** : tout ce qui suit `#` jusqu'à la fin de la ligne est ignoré.
   ```python
   # Fixer la graine à 42 pour garantir la reproductibilité du découpage train/test
   seed = 42
   ```
2. **Commentaire en fin de ligne** : à utiliser avec parcimonie, séparé du code par au moins deux espaces (convention PEP 8).
   ```python
   secondes_par_epoque = 8  # Estimation mesurée sur CPU local
   ```
3. **Docstring (`"""..."""`)** : chaîne de documentation placée en tête d'un fichier, d'une fonction ou d'une classe pour décrire son rôle. Contrairement à `#`, une docstring est accessible par Python lui-même (par exemple via `help()`).

**Le principe d'or du commentaire d'ingénieur** :
- **Mauvais commentaire** (paraphrase le code) : `# Ajoute 1 à x` devant `x = x + 1`.
- **Bon commentaire** (explique le *pourquoi*, une hypothèse ou une contrainte) : `# On ajoute 1 car les numéros d'époque affichés commencent à 1 et non à 0`.

---

## 3. Pratique / Code

Voici un petit script qui demande à l'utilisateur le nom d'un modèle et un nombre d'époques, convertit la saisie, puis affiche un résumé formaté en utilisant `sep` et `end`.

Le fichier exécutable se trouve dans [`exercises/experiment_logger.py`](exercises/experiment_logger.py).

```python
"""Démonstration 3.3 : utiliser print(), input() et des commentaires utiles."""


def main() -> None:
    """Enregistre les paramètres de base d'une expérience ML saisis par l'utilisateur."""
    # Afficher un en-tête lisible grâce à print()
    print("=== Journal d'expérience ML ===")

    # input() renvoie toujours une chaîne de caractères (str),
    # même si l'utilisateur tape un nombre.
    nom_modele = input("Nom du modèle (ex. LogisticRegression) : ")
    nb_epoques_texte = input("Nombre d'époques souhaité : ")

    # Conversion explicite en entier pour pouvoir effectuer un calcul numérique
    nb_epoques = int(nb_epoques_texte)
    secondes_par_epoque = 8  # Hypothèse de référence sur CPU local
    duree_estimee = nb_epoques * secondes_par_epoque

    # Utilisation des paramètres sep et end de print()
    print("\n--- Résumé de la configuration ---")
    print("Modèle", nom_modele, sep=" : ")
    print("Époques", nb_epoques, sep=" : ")
    print("Durée estimée", end=" : ")
    print(duree_estimee, "secondes")


if __name__ == "__main__":
    main()
```

Pour l'exécuter en mode interactif depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/03_print_input_comments/exercises/experiment_logger.py"
```

Pour le tester de manière reproductible sans saisie manuelle (en simulant les entrées `LogisticRegression` puis `10` via le terminal) :

```bash
printf "LogisticRegression\n10\n" | python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/03_print_input_comments/exercises/experiment_logger.py"
```

Sortie vérifiée avec l'entrée simulée ci-dessus :

```text
=== Journal d'expérience ML ===
Nom du modèle (ex. LogisticRegression) : Nombre d'époques souhaité : 
--- Résumé de la configuration ---
Modèle : LogisticRegression
Époques : 10
Durée estimée : 80 secondes
```

*(En mode interactif au clavier, chaque touche Entrée passe automatiquement à la ligne après votre saisie.)*

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier que `input()` renvoie du texte (`str`)** | `"10" * 8` renvoie `"1010101010101010"` au lieu de `80`, ou provoque une `TypeError` lors d'une addition avec un entier. | Convertir explicitement avec `int(...)` ou `float(...)` juste après la lecture (et gérer les erreurs plus tard avec `try/except`, voir `3.28`). |
| **Utiliser `input()` dans un pipeline automatisé ou un serveur** | Le script se bloque indéfiniment en attendant un humain devant le clavier. | Réserver `input()` aux outils interactifs en terminal ; pour les scripts ML automatisés, préférer les arguments de ligne de commande ou les fichiers de configuration. |
| **Sur-commenter des lignes évidentes** | Des commentaires comme `# affiche x` encombrent le fichier et deviennent vite obsolètes quand le code change. | Écrire un code auto-explicatif (noms de variables clairs) et commenter uniquement le **pourquoi** (règle métier, hypothèse, piège). |
| **Utiliser `"""..."""` au milieu du code comme commentaire multiligne** | Python crée réellement une chaîne de caractères temporaire, et les outils d'analyse peuvent la confondre avec une docstring. | Pour commenter plusieurs lignes, préfixer chaque ligne par `#` (raccourci `Cmd+/` ou `Ctrl+/` dans VS Code). |

---

## 5. Vérification

### Questions de compréhension

1. Que fait exactement `print("A", "B", "C", sep="-", end="!\n")` ?
2. Si l'utilisateur tape `5` lors d'un appel à `x = input("Nombre : ")`, quel est le résultat de `x + x` ? Pourquoi ?
3. Quelle différence y a-t-il entre un commentaire `#` et une docstring `"""..."""` ?

### Mini-exercice pratique

Modifie [`exercises/experiment_logger.py`](exercises/experiment_logger.py) pour :
1. Demander aussi le nom du jeu de données (`nom_dataset = input("Nom du dataset : ")`).
2. Afficher cette nouvelle information dans le résumé avec `sep=" : "`.
3. Tester ton script depuis le terminal avec `printf "RandomForest\n12\nIris\n" | python3 "..."` et vérifier que la durée affichée est bien `96 secondes`.

---

## 6. À retenir

- `print()` affiche des données sur la sortie standard et se personnalise facilement grâce aux paramètres `sep` (séparateur) et `end` (fin de ligne).
- `input()` lit une saisie clavier et renvoie **toujours** une chaîne de caractères (`str`), qu'il faut convertir (`int`, `float`) avant tout calcul numérique.
- Les commentaires `#` servent à expliquer **pourquoi** le code fait un choix donné, pas à traduire mot à mot la syntaxe Python.
- Les docstrings `"""..."""` documentent le rôle d'un module, d'une fonction ou d'une classe.
- Dans les scripts ML non interactifs, `input()` est remplacé par des paramètres ou des fichiers de configuration pour permettre l'automatisation.

---

## Références

- Documentation officielle Python — *Built-in Functions (`print`, `input`)* : https://docs.python.org/3/library/functions.html
- PEP 8 — *Style Guide for Python Code (Comments)* : https://peps.python.org/pep-0008/#comments
- PEP 257 — *Docstring Conventions* : https://peps.python.org/pep-0257/
