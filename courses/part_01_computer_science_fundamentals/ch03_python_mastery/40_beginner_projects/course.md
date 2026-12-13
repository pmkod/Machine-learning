# 3.40. Mini-projets débutants (calculatrice interactive, jeu du nombre mystère, gestionnaire de tâches en console)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3G/3H : Qualité et Projets
- **Point du sommaire** : `3.40. Mini-projets débutants (calculatrice interactive, jeu du nombre mystère, gestionnaire de tâches en console)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Lire un cours sur les boucles, les conditions, les fonctions et les exceptions donne l'illusion de maîtriser Python. Le vrai passage à la pratique arrive lorsqu'on assemble toutes ces notions dans un programme complet, même modeste, qui doit **dialoguer avec un utilisateur, gérer des erreurs de saisie et maintenir un état cohérent**.

Ces trois mini-projets progressifs sont conçus comme une introduction pratique au génie logiciel :
1. **Calculatrice interactive** : valider une entrée, router vers une opération et gérer les erreurs (`ZeroDivisionError`, `ValueError`).
2. **Jeu du nombre mystère** : combiner boucle `while`, conditions, suivi de l'historique et stratégie algorithmique (recherche dichotomique).
3. **Gestionnaire de tâches en console** : modéliser des données structurées (`dataclass`), gérer un état mutable (ajouter, marquer terminé, filtrer) et séparer la logique métier de l'affichage.

---

## 2. Explication structurée

### Le principe d'architecture clé : séparer logique métier et interface console

L'erreur la plus fréquente dans un premier projet console consiste à tout mettre dans une seule grande boucle `while True:` remplie de `input()` et de `print()`. Un tel code est **impossible à tester automatiquement** et difficile à faire évoluer (par exemple, pour passer d'une console à une API web ou une interface graphique).

L'architecture propre sépare deux couches distinctes :

```text
[ Interface Console (CLI) ]  <-- lit input(), affiche print(), gère le menu
            |
            v  (appels de fonctions / méthodes typées)
[    Logique métier       ]  <-- fonctions pures ou classes testables sans input()
```

### Plan de conception des trois mini-projets

| Mini-projet | Notions Python mobilisées | Découpage recommandé | Cas limites à prévoir |
| :--- | :--- | :--- | :--- |
| **1. Calculatrice** | `float`, `if/elif`, fonctions, exceptions (`ValueError`, `ZeroDivisionError`) | `calculate(left, operator, right) -> float` + boucle de saisie | Division par zéro, opérateur inconnu, saisie non numérique (`"abc"`). |
| **2. Nombre mystère** | `random.randint`, boucle `while`, compteur d'essais, comparaisons | `evaluate_guess(secret, guess) -> str` + boucle de jeu | Nombre hors bornes (`[1, 100]`), saisie vide ou non entière, nombre max d'essais. |
| **3. Gestionnaire de tâches** | `@dataclass`, classes, listes, compréhensions, `KeyError` | `Task` + `TaskManager` (`add_task`, `complete_task`, `list_tasks`) | Titre vide ou composé d'espaces, identifiant inexistant, liste vide. |

### Lien avec l'ingénierie Machine Learning

Ces réflexes sont directement transférables aux projets ML :
- **Séparer la logique métier de l'I/O** prépare à découpler un modèle (entraînement/inférence) de son script CLI ou de son serveur d'API.
- **Valider les entrées dès la frontière du système** évite que des valeurs invalides ne corrompent silencieusement un pipeline.
- **Modéliser des entités claires** (`Task`, puis demain `ExperimentConfig`, `DatasetSplit`) rend le code auto-documenté.

---

## 3. Pratique / Code

Le script [`exercises/beginner_projects_demo.py`](exercises/beginner_projects_demo.py) implémente la logique métier complète et testable des trois mini-projets, suivie d'une démonstration déterministe (sans bloquer sur `input()`).

```python
@dataclass
class Task:
    """Représente une tâche à accomplir."""

    task_id: int
    title: str
    done: bool = False


class TaskManager:
    """Gère une liste de tâches en mémoire."""

    def __init__(self) -> None:
        self._tasks: list[Task] = []
        self._next_id: int = 1

    def add_task(self, title: str) -> Task:
        cleaned = title.strip()
        if not cleaned:
            raise ValueError("Le titre d'une tâche ne peut pas être vide.")
        task = Task(task_id=self._next_id, title=cleaned)
        self._tasks.append(task)
        self._next_id += 1
        return task
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/40_beginner_projects/exercises/beginner_projects_demo.py"
```

Sortie observée :

```text
=== 1. Calculatrice ===
12 + 8 = 20
15 / 4 = 3.75
9 / 0 -> Erreur : Division par zéro impossible.

=== 2. Jeu du nombre mystère (secret = 73) ===
Essai 1 :  50 -> PLUS_GRAND
Essai 2 :  75 -> PLUS_PETIT
Essai 3 :  62 -> PLUS_GRAND
Essai 4 :  68 -> PLUS_GRAND
Essai 5 :  71 -> PLUS_GRAND
Essai 6 :  73 -> TROUVE

=== 3. Gestionnaire de tâches ===
[x] #1 Réviser les listes et dictionnaires
[ ] #2 Écrire les tests unitaires
[ ] #3 Nettoyer le script CSV
Tâches restantes : 2
```

**Ce que cet exemple montre :**
- Chaque mini-projet expose des fonctions ou méthodes réutilisables que l'on peut brancher en 10 lignes sur une boucle `input()` interactive **ou** appeler depuis `pytest`.
- Dans le jeu du nombre mystère, la stratégie dichotomique trouve n'importe quel entier entre 1 et 100 en au plus 7 essais ($\lceil \log_2(100) \rceil = 7$).

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Mélanger `input()` / `print()` dans la logique de calcul** | Rend impossible le test automatique sans simuler l'entrée standard. | Isoler le calcul pur (`calculate`, `evaluate_guess`, `TaskManager`) et garder `input()`/`print()` uniquement dans une fonction `run_cli()`. |
| **Utiliser `eval(input())` pour la calculatrice** | Faille de sécurité critique : l'utilisateur peut exécuter n'importe quelle commande système. | Parser explicitement les opérandes et l'opérateur, et n'autoriser qu'une liste blanche d'opérations. |
| **Attraper `except Exception:` sans distinction** | Masque les vrais bugs de programmation (`TypeError`, fautes de frappe) au même titre que les erreurs utilisateur. | Attraper uniquement les exceptions attendues (`ValueError`, `ZeroDivisionError`, `KeyError`). |
| **Réutiliser l'index de liste comme identifiant de tâche** | Si on supprime la tâche #1, tous les numéros suivants changent et l'utilisateur supprime la mauvaise tâche. | Attribuer un identifiant unique croissant (`_next_id`) indépendant de la position dans la liste. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi est-il fortement déconseillé d'utiliser `eval()` pour implémenter une calculatrice interactive ?
2. Quels sont les avantages concrets de séparer `TaskManager` (logique métier) d'une fonction de menu console (`input()` / `print()`) ?
3. Dans le jeu du nombre mystère entre 1 et 100, combien d'essais faut-il au maximum avec une stratégie dichotomique, et pourquoi ?

### Mini-exercice pratique

Enrichis [`exercises/beginner_projects_demo.py`](exercises/beginner_projects_demo.py) avec l'une des extensions suivantes (ou les trois) :
1. **Calculatrice** : ajouter l'opérateur puissance `**` et une fonction `parse_expression(text: str) -> tuple[float, str, float]` qui découpe `"12.5 * 4"`.
2. **Gestionnaire de tâches** : ajouter une méthode `delete_task(task_id: int) -> None` qui lève `KeyError` si l'identifiant n'existe pas.
3. **Tests** : écrire 3 `assert` dans une fonction `run_checks()` pour vérifier vos nouvelles fonctionnalités.

---

## 6. À retenir

- Un bon mini-projet commence par une **séparation nette** entre la logique métier (testable) et l'interface utilisateur (`input`/`print`).
- La **validation des entrées** et la gestion ciblée des exceptions (`ValueError`, `ZeroDivisionError`, `KeyError`) rendent un programme robuste.
- Ne jamais utiliser `eval()` sur une entrée utilisateur.
- Utiliser des structures claires (`@dataclass`, classes avec méthodes bien nommées, identifiants stables) prépare directement à des architectures logicielles plus ambitieuses.

---

## Références

- Documentation officielle Python — *The Python Tutorial* (sections *Control Flow*, *Data Structures*, *Errors and Exceptions*, *Classes*).
- Documentation officielle Python — Module `dataclasses` (*Data Classes*).
- Documentation officielle Python — Module `random` (*Generate pseudo-random numbers*).
