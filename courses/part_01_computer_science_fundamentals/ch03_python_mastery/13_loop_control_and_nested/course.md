# 3.13. Contrôle de boucles (`break`, `continue`, `else`) et boucles imbriquées

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise)
- **Point du sommaire** : `3.13. Contrôle de boucles (break, continue, else) et boucles imbriquées` (`sources/table_of_contents.md`)

---

## 1. Intuition

Lorsqu'une boucle tourne sur des milliers de données ou des dizaines d'époques d'entraînement, on a souvent besoin d'un contrôle fin sur son déroulement :
- **Sauter un élément défectueux** sans interrompre tout le traitement (ex. une ligne corrompue ou une métrique manquante) → c'est le rôle de **`continue`**.
- **Arrêter la boucle dès qu'un objectif ou un seuil critique est atteint** (ex. *early stopping* quand le modèle commence à sur-apprendre) → c'est le rôle de **`break`**.
- **Savoir si la boucle est allée jusqu'au bout sans être interrompue** → c'est le rôle de la clause **`else`** d'une boucle, une particularité très pratique de Python.

Enfin, lorsque l'on doit explorer toutes les combinaisons de plusieurs paramètres (comme une **recherche par grille** / *grid search* sur le *learning rate* et la taille de lot) ou parcourir une matrice 2D, on place une boucle dans une autre : ce sont les **boucles imbriquées**.

---

## 2. Explication structurée

### `break` et `continue` : modifier le flux d'une boucle

| Instruction | Effet immédiat | Cas d'usage typique en ML |
| :--- | :--- | :--- |
| **`continue`** | Interrompt **l'itération courante** et passe directement à la suivante. | Ignorer un échantillon corrompu, vide ou contenant `None` / `NaN`. |
| **`break`** | Quitte **immédiatement** la boucle englobante la plus proche. | *Early stopping* (arrêter l'entraînement si la perte de validation ne baisse plus), ou stopper une recherche dès que l'élément est trouvé. |

```text
for x in sequence:
    if est_invalide(x):
        continue  ----------> passe directement au prochain x
    if condition_arret(x):
        break     ----------> sort définitivement de la boucle (et saute le `else`)
    traiter(x)
```

### La clause `else` d'une boucle (`for ... else` et `while ... else`)

En Python, une boucle `for` ou `while` peut posséder une clause `else:`. Son nom prête souvent à confusion au début : il faut la lire comme **« si aucun `break` n'a été exécuté »** (*no-break*).

- Si la boucle se termine **normalement** (tous les éléments ont été parcourus, ou la condition du `while` est devenue fausse) → le bloc `else` **s'exécute**.
- Si la boucle est interrompue par un **`break`** → le bloc `else` est **ignoré**.

Cela évite souvent de créer une variable booléenne drapeau (`found = False`) juste pour savoir si un `break` a eu lieu.

### Boucles imbriquées et complexité

Une boucle imbriquée exécute **l'intégralité** de la boucle interne pour **chaque** itération de la boucle externe :

```python
for lr in learning_rates:       # N valeurs
    for bs in batch_sizes:      # M valeurs
        ...                     # Exécuté N * M fois
```

Point d'attention d'ingénieur : le nombre d'itérations est **multiplicatif**.
- 2 boucles de taille 100 → $100 \times 100 = 10\,000$ itérations ($O(n^2)$).
- 3 boucles de taille 100 → $100^3 = 1\,000\,000$ itérations ($O(n^3)$).

C'est la raison pour laquelle une *grid search* naïve sur 6 hyperparamètres explose vite en temps de calcul (on utilise alors `itertools.product` pour aplatir le code, ou une recherche aléatoire / bayésienne en ML).

> **Portée de `break`** : dans des boucles imbriquées, `break` ne sort **que de la boucle la plus interne**. Pour sortir de plusieurs niveaux proprement, le réflexe idiomatique en Python est d'encapsuler les boucles dans une **fonction** et d'utiliser `return`.

---

## 3. Pratique / Code

Le script [`exercises/early_stopping_and_grid.py`](exercises/early_stopping_and_grid.py) démontre :
1. `continue`, `break` et `for ... else` dans une simulation d'*early stopping* d'entraînement ;
2. Des boucles imbriquées dans une mini-recherche par grille (*grid search*) sur deux hyperparamètres.

```python
"""Contrôle de boucles (continue, break, for...else) et boucles imbriquées (grid search)."""


def run_early_stopping(val_losses: list[float | None], patience: int = 2) -> None:
    """Simule un entraînement avec lots invalides (continue), early stopping (break) et for...else."""
    best_loss = float("inf")
    epochs_without_improvement = 0

    for epoch, loss in enumerate(val_losses, start=1):
        if loss is None:
            print(f"  Époque {epoch} : métrique manquante -> ignorée (continue)")
            continue

        if loss < best_loss:
            best_loss = loss
            epochs_without_improvement = 0
            print(f"  Époque {epoch} : val_loss={loss:.3f} (nouveau meilleur)")
        else:
            epochs_without_improvement += 1
            print(f"  Époque {epoch} : val_loss={loss:.3f} (sans amélioration : {epochs_without_improvement}/{patience})")

        if epochs_without_improvement >= patience:
            print(f"  -> Early stopping déclenché à l'époque {epoch} (break).")
            break
    else:
        print("  -> Toutes les époques se sont terminées sans early stopping (clause else).")


def grid_search_demo(learning_rates: list[float], batch_sizes: list[int]) -> None:
    """Illustre une recherche par grille (boucles imbriquées) sur 2 hyperparamètres."""
    print("Combinaisons explorées (grid search) :")
    best_config: tuple[float, int] | None = None
    best_score = -1.0

    for lr in learning_rates:
        for bs in batch_sizes:
            # Score synthétique déterministe pour illustrer la sélection
            score = round(1.0 - abs(lr - 0.01) * 10 - abs(bs - 32) * 0.002, 4)
            print(f"  lr={lr:<5} | batch_size={bs:<2} -> score={score:.4f}")
            if score > best_score:
                best_score = score
                best_config = (lr, bs)

    print(f"Meilleure configuration : lr={best_config[0]}, batch_size={best_config[1]} (score={best_score:.4f})")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/13_loop_control_and_nested/exercises/early_stopping_and_grid.py"
```

Sortie réelle vérifiée :

```text
=== Scénario 1 : Early stopping déclenché ===
  Époque 1 : val_loss=0.800 (nouveau meilleur)
  Époque 2 : métrique manquante -> ignorée (continue)
  Époque 3 : val_loss=0.650 (nouveau meilleur)
  Époque 4 : val_loss=0.670 (sans amélioration : 1/2)
  Époque 5 : val_loss=0.690 (sans amélioration : 2/2)
  -> Early stopping déclenché à l'époque 5 (break).

=== Scénario 2 : Entraînement complet (clause else exécutée) ===
  Époque 1 : val_loss=0.800 (nouveau meilleur)
  Époque 2 : val_loss=0.720 (nouveau meilleur)
  Époque 3 : val_loss=0.650 (nouveau meilleur)
  -> Toutes les époques se sont terminées sans early stopping (clause else).

=== Scénario 3 : Boucles imbriquées (Grid Search) ===
Combinaisons explorées (grid search) :
  lr=0.001 | batch_size=16 -> score=0.8780
  lr=0.001 | batch_size=32 -> score=0.9100
  lr=0.01  | batch_size=16 -> score=0.9680
  lr=0.01  | batch_size=32 -> score=1.0000
  lr=0.05  | batch_size=16 -> score=0.5680
  lr=0.05  | batch_size=32 -> score=0.6000
Meilleure configuration : lr=0.01, batch_size=32 (score=1.0000)
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Croire que `break` sort de toutes les boucles imbriquées** | `break` ne quitte que la boucle la plus interne ; la boucle externe continue de tourner. | Isoler la recherche dans une fonction et utiliser `return` pour sortir proprement de plusieurs niveaux. |
| **Placer `continue` avant l'incrémentation dans un `while`** | Si `i += 1` est après `continue`, `i` n'est jamais incrémenté → boucle infinie garantie. | Mettre à jour le compteur avant `continue` (ou préférer une boucle `for`). |
| **Mal interpréter `for ... else`** | Penser que `else` s'exécute quand la liste est vide uniquement, ou à la place de la boucle. | Retenir la règle : **`else` s'exécute si et seulement si aucun `break` n'a été rencontré** (y compris si la séquence est vide). |
| **Empiler 3+ boucles imbriquées sans mesurer le coût** | Explosion combinatoire silencieuse ($O(n^3)$, $O(n^4)$) et code illisible. | Utiliser `itertools.product()` pour aplatir la syntaxe, vectoriser avec NumPy quand c'est du calcul numérique, ou changer d'algorithme. |
| **Réutiliser le même nom de variable dans deux boucles imbriquées (`for i in ...: for i in ...:`)** | La boucle interne écrase silencieusement la variable `i` de la boucle externe. | Toujours donner des noms explicites et distincts (`for row in matrix: for col in row:`). |

---

## 5. Vérification

### Questions de compréhension

1. Dans `run_early_stopping`, pourquoi l'époque 6 (`0.60`) du scénario 1 n'est-elle jamais évaluée, et pourquoi le message de la clause `else` ne s'affiche-t-il pas ?
2. Si l'on passe une liste vide `[]` à `run_early_stopping([])`, la clause `else` s'exécute-t-elle ? Pourquoi ?
3. Combien de configurations seraient évaluées par `grid_search_demo` si l'on ajoutait une 3e boucle sur 4 valeurs de régularisation (`weight_decay`) avec 3 `learning_rates` et 2 `batch_sizes` ?

### Mini-exercice pratique

Modifie [`exercises/early_stopping_and_grid.py`](exercises/early_stopping_and_grid.py) :
1. Dans `grid_search_demo`, ajoute un critère d'arrêt précoce : si une configuration atteint un `score >= 0.999`, affiche `"Score cible atteint, arrêt de la recherche."` et quitte **les deux boucles** proprement en retournant `best_config` (au lieu d'afficher seulement à la fin).
2. Exécute le script et vérifie que les configurations avec `lr=0.05` ne sont plus évaluées.

---

## 6. À retenir

- **`continue`** saute directement à l'itération suivante ; **`break`** quitte immédiatement la boucle englobante la plus proche.
- La clause **`else`** associée à `for` ou `while` s'exécute uniquement si la boucle se termine **sans jamais avoir exécuté `break`**.
- Les **boucles imbriquées** multiplient le nombre d'itérations : gardez un œil sur la complexité et utilisez des noms de variables distincts.
- Pour sortir proprement de plusieurs boucles imbriquées, encapsulez-les dans une fonction et utilisez **`return`**.

---

## Références

- Documentation officielle Python — *`break` and `continue` Statements, and `else` Clauses on Loops* : https://docs.python.org/3/tutorial/controlflow.html#break-and-continue-statements
- Documentation officielle Python — *`itertools.product`* : https://docs.python.org/3/library/itertools.html#itertools.product
- Luciano Ramalho, *Fluent Python* (2e éd., O'Reilly) — notions sur les itérables et le contrôle de flux idiomatique.
