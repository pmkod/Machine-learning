# 3.11. Boucles `while` : répéter tant qu'une condition est vraie

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise)
- **Point du sommaire** : `3.11. Boucles while : répéter tant qu'une condition est vraie` (`sources/table_of_contents.md`)

---

## 1. Intuition

Certaines tâches ne s'arrêtent pas après un nombre fixé d'étapes connu à l'avance : elles continuent **tant qu'un objectif n'est pas atteint**.

Exemples concrets :
- Demander une saisie à un utilisateur **tant que** sa réponse n'est pas valide.
- Réessayer une requête réseau **tant que** le serveur ne répond pas (dans la limite de 5 tentatives).
- En Machine Learning : ajuster les paramètres d'un modèle par descente de gradient **tant que** l'erreur diminue encore de manière significative.

La boucle `while` exprime exactement cette idée : **répéter un bloc d'instructions tant qu'une condition reste vraie**.

---

## 2. Explication structurée

### Syntaxe et mécanique d'exécution

```python
while condition:
    # Bloc répété tant que `condition` est évaluée comme True
    ...
```

Le cycle de vie d'une boucle `while` suit toujours 3 phases :

```text
[ 1. Initialisation ]  -->  [ 2. Évaluation de la condition ] --(False)--> Sortie de boucle
                                       |
                                    (True)
                                       v
                            [ 3. Corps + Mise à jour de l'état ]
                                       |
                                       +------> retour à l'étape 2
```

1. **Initialisation** : avant la boucle, on prépare les variables testées par la condition (ex. `step = 0`, `converged = False`).
2. **Test** : avant **chaque** itération, Python évalue la condition. Si elle est déjà fausse au départ, le corps n'est **jamais** exécuté (0 itération).
3. **Progression (mise à jour)** : à l'intérieur du corps, l'état doit évoluer vers la sortie, sinon la boucle ne se termine jamais (**boucle infinie**).

### Le principe du double critère d'arrêt en ingénierie

En calcul numérique et en Machine Learning (optimisation, recherche itérative, *retry* réseau), une condition de convergence seule (`delta >= tolerance`) est **dangereuse** : si le taux d'apprentissage (*learning rate*) est mal réglé, l'algorithme peut osciller ou diverger indéfiniment.

Le bon réflexe d'ingénieur consiste à combiner **deux critères d'arrêt** :
- Un **critère de succès / convergence** (`not converged`) ;
- Un **garde-fou borné** (`step < max_steps`).

```python
while step < max_steps and not converged:
    ...
```

Ainsi, la terminaison de la boucle est **mathématiquement garantie**.

### Le motif `while True:` avec sortie explicite

Dans certains cas (ex. lire un flux jusqu'à une ligne sentinelle ou valider une entrée utilisateur), on ne connaît la condition d'arrêt qu'après avoir exécuté le début du corps. On utilise parfois une boucle `while True:` accompagnée d'un `break` clair, ou — depuis Python 3.8 — l'**opérateur morse (`:=`)** pour éviter la duplication :

```python
# Avec l'opérateur d'affectation := (PEP 572, Python 3.8+)
while (line := stream.readline()) != "":
    process(line)
```

### Quand choisir `while` plutôt que `for` ?

| Situation | Boucle recommandée |
| :--- | :--- |
| Nombre d'itérations inconnu à l'avance (convergence, validation, attente d'événement) | `while` |
| Parcours d'une collection (liste, fichier, dictionnaire) ou d'un nombre connu d'étapes (`range`) | `for` (point `3.12`) |

---

## 3. Pratique / Code

L'exemple ci-dessous minimise la fonction quadratique $f(x) = (x - 3)^2$ (dont le minimum est en $x = 3$) par descente de gradient simple. La boucle `while` s'arrête dès que le pas devient inférieur à `tolerance`, ou au bout de `max_steps` itérations si la convergence est trop lente.

Le script exécutable se trouve dans [`exercises/gradient_descent_while.py`](exercises/gradient_descent_while.py).

```python
"""Boucle while avec critère de convergence et garde-fou d'itérations maximales."""


def minimize_quadratic(
    start_x: float,
    learning_rate: float = 0.2,
    tolerance: float = 1e-4,
    max_steps: int = 50,
) -> tuple[float, int, bool]:
    """Minimise f(x) = (x - 3)^2 par descente de gradient simple.

    Retourne (x_final, nombre_etapes, a_converge).
    """
    x = start_x
    step = 0
    converged = False

    while step < max_steps and not converged:
        # Dérivée de f(x) = (x - 3)^2 -> f'(x) = 2 * (x - 3)
        gradient = 2.0 * (x - 3.0)
        new_x = x - learning_rate * gradient
        delta = abs(new_x - x)

        x = new_x
        step += 1

        if delta < tolerance:
            converged = True

    return x, step, converged


if __name__ == "__main__":
    for lr in (0.2, 0.02):
        final_x, steps, ok = minimize_quadratic(start_x=10.0, learning_rate=lr, max_steps=30)
        status = "convergé" if ok else "arrêté (max_steps atteint)"
        print(f"lr={lr:<4} -> x={final_x:.5f}, étapes={steps:2d}, statut={status}")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/11_while_loops/exercises/gradient_descent_while.py"
```

Sortie réelle vérifiée :

```text
lr=0.2  -> x=3.00009, étapes=22, statut=convergé
lr=0.02 -> x=5.05700, étapes=30, statut=arrêté (max_steps atteint)
```

**Ce que cet exemple montre :**
- Avec `lr=0.2`, l'algorithme converge près de $x = 3$ en 22 étapes.
- Avec `lr=0.02`, le pas est trop petit pour atteindre la tolérance en 30 étapes : le garde-fou `max_steps` stoppe proprement la boucle et signale clairement que la convergence n'est pas atteinte (`ok=False`).

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier de mettre à jour la variable de contrôle** | La condition reste vraie indéfiniment : le programme gèle (boucle infinie) et consomme 100 % du CPU. | Vérifier explicitement que chaque chemin dans le corps rapproche de la condition de sortie (`step += 1`). |
| **Tester l'égalité exacte entre flottants (`while x != 3.0:`)** | À cause des arrondis en virgule flottante IEEE 754, `x` peut ne jamais valoir exactement `3.0`. | Utiliser une tolérance (`abs(new_x - x) < tolerance` ou `math.isclose()`). |
| **Absence de borne maximale (`max_steps`)** | Un paramètre divergent (ex. `lr=1.5`) empêche la convergence et bloque le programme. | Toujours associer un compteur borné (`max_steps`, `max_retries` ou un *timeout*) aux boucles de convergence. |
| **Erreur de borne (*off-by-one* : `<=` au lieu de `<`)** | `step = 0` avec `while step <= max_steps:` exécute `max_steps + 1` itérations au lieu de `max_steps`. | Partir de `step = 0` avec `step < max_steps` et vérifier sur un petit cas (`max_steps = 1`). |

---

## 5. Vérification

### Questions de compréhension

1. Combien de fois le corps de la boucle `while` est-il exécuté si `max_steps` vaut `0` dans `minimize_quadratic` ?
2. Que se passe-t-il mathématiquement et dans le script si l'on appelle `minimize_quadratic(start_x=10.0, learning_rate=1.2, max_steps=10)` ? Pourquoi le garde-fou `max_steps` sauve-t-il l'exécution ?
3. Pourquoi déconseille-t-on d'écrire `while x != 3.0:` pour arrêter un algorithme numérique ?

### Mini-exercice pratique

Modifie [`exercises/gradient_descent_while.py`](exercises/gradient_descent_while.py) pour :
1. Tester aussi `lr = 1.2` dans la boucle de test du bloc `__main__`.
2. Ajouter un garde-fou supplémentaire dans la boucle : si `abs(x) > 1e6`, arrêter la boucle immédiatement (en affichant ou en retournant un indicateur de divergence) pour éviter un dépassement numérique (*overflow*).

---

## 6. À retenir

- La boucle `while` répète un bloc **tant qu'une condition reste vraie**, ce qui est idéal lorsque le nombre d'itérations n'est pas connu à l'avance.
- La condition est évaluée **avant chaque itération** (le corps peut donc s'exécuter 0 fois).
- Pour éviter les boucles infinies en ingénierie, combinez toujours un **critère métier/convergence** avec une **borne maximale d'itérations** (`max_steps`).
- N'utilisez jamais `!=` ou `==` sur des nombres flottants comme condition d'arrêt : comparez avec une tolérance (`abs(...) < tol`).

---

## Références

- Documentation officielle Python — *The `while` statement* : https://docs.python.org/3/reference/compound_stmts.html#the-while-statement
- Documentation officielle Python — *First Steps Towards Programming* : https://docs.python.org/3/tutorial/introduction.html#first-steps-towards-programming
- PEP 572 — *Assignment Expressions* (`:=`) : https://peps.python.org/pep-0572/
