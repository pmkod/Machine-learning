# 3.7. Manipulation des chaînes de caractères (indexation, slicing, méthodes courantes et f-strings)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3A : Premiers pas
- **Point du sommaire** : `3.7. Manipulation des chaînes de caractères (indexation, slicing, méthodes courantes et f-strings)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Une **chaîne de caractères (`str`)** est une séquence ordonnée de caractères (lettres, chiffres, espaces, ponctuation, symboles Unicode). En ingénierie logicielle et en Machine Learning, les chaînes sont omniprésentes : nettoyer des avis clients avant un modèle NLP, parser des noms de fichiers (`model_epoch05_val0.91.pt`), lire des logs ou afficher un tableau de métriques propre dans le terminal.

Deux idées fondamentales rendent la manipulation des `str` très intuitive en Python :
1. Chaque caractère possède une **position numérotée** (un *index*), accessible depuis le début (`0, 1, 2...`) ou depuis la fin (`-1, -2...`).
2. Une chaîne est **immuable** : on ne modifie jamais une chaîne « sur place » ; chaque transformation crée et renvoie une **nouvelle chaîne**.

---

## 2. Explication structurée

### 1. Indexation et *slicing* (tranchage)

Prenons la chaîne `tag = "resnet50_v2"` (longueur `len(tag) == 11`) :

```text
Caractère :   r    e    s    n    e    t    5    0    _    v    2
Index +   :   0    1    2    3    4    5    6    7    8    9   10
Index -   : -11  -10   -9   -8   -7   -6   -5   -4   -3   -2   -1
```

- **Indexation** `s[i]` : extrait un caractère unique.
  - `tag[0]` → `'r'` (Python commence toujours à **0**).
  - `tag[-1]` → `'2'` (dernier caractère).
  - Un index hors limites (`tag[20]`) lève une `IndexError`.
- ***Slicing*** `s[debut:fin:pas]` : extrait une sous-chaîne avec **`debut` inclus** et **`fin` exclu** (`[debut, fin)`).
  - `tag[:6]` → `'resnet'` (du début jusqu'à l'index 6 exclu).
  - `tag[6:8]` → `'50'`.
  - `tag[-2:]` → `'v2'` (les 2 derniers caractères).
  - `tag[::-1]` → `'2v_05tenser'` (pas négatif = inversion).
  - Contrairement à l'indexation, un *slice* hors bornes ne plante pas : `tag[0:100]` renvoie simplement `'resnet50_v2'`.

### 2. Immutabilité des chaînes

En Python, les `str` sont **immuables** : tenter `tag[0] = "R"` lève une `TypeError`. Pour transformer une chaîne, on en construit une nouvelle (`tag = "R" + tag[1:]`) ou on capture le retour d'une méthode (`cleaned = raw.strip()`).

### 3. Méthodes courantes indispensables

| Méthode / Opérateur | Effet | Exemple | Résultat |
| :--- | :--- | :--- | :--- |
| `.strip()` | Supprime les espaces / sauts de ligne au début et à la fin | `"  ok \n".strip()` | `"ok"` |
| `.lower()` / `.upper()` | Convertit en minuscules / majuscules | `"MLOps".lower()` | `"mlops"` |
| `.replace(old, new)` | Remplace toutes les occurrences de `old` par `new` | `"a-b-c".replace("-", "_")` | `"a_b_c"` |
| `.split(sep)` | Découpe la chaîne en `list[str]` (par défaut : sur tous les espaces) | `"a  b c".split()` | `['a', 'b', 'c']` |
| `sep.join(iterable)` | Assemble une séquence de chaînes avec le séparateur `sep` | `"_".join(["v1", "prod"])` | `"v1_prod"` |
| `.startswith(p)` / `.endswith(s)` | Vérifie un préfixe / suffixe (renvoie `bool`) | `"data.csv".endswith(".csv")` | `True` |
| `sub in s` | Teste la présence d'une sous-chaîne (renvoie `bool`) | `"rapide" in "très rapide"` | `True` |

> **Astuce pratique** : `.split()` sans argument fusionne automatiquement les espaces multiples et supprime les espaces en début/fin (`"  a   b  ".split()` → `['a', 'b']`), ce qui est idéal pour normaliser du texte brut.

### 4. Formatage moderne : les *f-strings* (PEP 498)

Depuis Python 3.6, les **f-strings** (`f"..."`) sont la manière standard, la plus lisible et la plus rapide d'insérer des expressions Python dans une chaîne. Elles acceptent un **mini-langage de formatage** après `:` :

| Syntaxe | Rôle | Exemple | Sortie |
| :--- | :--- | :--- | :--- |
| `f"{x:.4f}"` | Flottant avec 4 décimales fixes | `f"{0.23174:.4f}"` | `'0.2317'` |
| `f"{x:.1%}"` | Pourcentage avec 1 décimale (multiplie par 100) | `f"{0.842:.1%}"` | `'84.2%'` |
| `f"{n:,}"` | Séparateur de milliers | `f"{12500:,}"` | `'12,500'` |
| `f"{s:<15}"` / `f"{s:>8}"` | Alignement à gauche / droite sur une largeur fixe | `f"{'acc':<6}"` | `'acc   '` |
| `f"{var=}"` | Mode débogage (Python 3.8+) : affiche nom et valeur | `f"{epoch=}"` | `'epoch=3'` |

---

## 3. Pratique / Code

Le script ci-dessous combine indexation/slicing, nettoyage d'un texte brut (mini-pipeline NLP) et affichage aligné de métriques d'expériences ML avec des *f-strings*.

Le fichier exécutable se trouve dans [`exercises/string_manipulation.py`](exercises/string_manipulation.py).

```python
def normalize_text(raw_text: str) -> str:
    """Nettoie un texte brut (espaces superflus, casse, ponctuation simple)."""
    cleaned = raw_text.strip().lower()
    cleaned = cleaned.replace("!", "").replace(",", "")
    tokens = cleaned.split()
    return " ".join(tokens)


def format_experiment_row(
    model_name: str,
    accuracy: float,
    loss: float,
    n_samples: int,
) -> str:
    """Formate une ligne de tableau de métriques avec des f-strings."""
    return f"{model_name:<18} | acc={accuracy:>6.1%} | loss={loss:>6.4f} | n={n_samples:>8,}"
```

Pour exécuter le script complet depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/07_strings/exercises/string_manipulation.py"
```

Sortie réelle vérifiée :

```text
=== 1. Indexation et slicing ===
Chaîne complète : 'resnet50_v2' (longueur=11)
Premier / dernier caractère : 'r' / '2'
Préfixe tag[:6]  : 'resnet'
Suffixe tag[-2:] : 'v2'
Inversion [::-1] : '2v_05tenser'

=== 2. Nettoyage de texte (pipeline NLP minimal) ===
Brut     : '   Super   MODÈLE,   très Rapide !   '
Nettoyé  : 'super modèle très rapide'
Tokens   : ['super', 'modèle', 'très', 'rapide']
Contient 'rapide' : True

=== 3. Formatage avec f-strings ===
baseline_logreg    | acc= 84.2% | loss=0.4123 | n=  12,500
xgboost_tuned      | acc= 91.8% | loss=0.2317 | n=  12,500
Debug f-string : epoch=3, normalized='super modèle très rapide'
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier que les méthodes `str` ne modifient pas la chaîne** | Écrire `text.strip()` sans réaffecter le résultat ne change absolument rien à `text`. | Toujours capturer le retour : `text = text.strip().lower()`. |
| **Confondre borne de fin incluse et exclue dans un *slice*** | `s[0:3]` extrait 3 caractères (indices `0, 1, 2`), pas 4. Une erreur d'indice de 1 (*off-by-one*) coupe les préfixes ou extensions. | Retenir la règle : `len(s[a:b]) == b - a` (pour `0 <= a <= b <= len(s)`). |
| **Concaténer en boucle avec `+=` sur des milliers de chaînes** | Comme `str` est immuable, chaque `+=` recopie toute la chaîne accumulée, ce qui peut dégrader les performances en $O(n^2)$. | Accumuler les morceaux dans une liste puis assembler en une fois avec `"".join(parts)` (ou `"\n".join(lines)`). |
| **Utiliser `split(" ")` au lieu de `split()` sur du texte sale** | `"a  b".split(" ")` produit `['a', '', 'b']` (une chaîne vide parasite) dès qu'il y a des espaces consécutifs. | Utiliser `.split()` sans argument pour découper sur n'importe quelle suite d'espaces/tabulations/retours à la ligne. |
| **Construire des requêtes SQL ou commandes shell avec des f-strings** | Introduit des failles critiques d'injection (SQL injection, command injection) si les variables viennent de l'extérieur. | Réserver les f-strings à l'affichage, aux logs et aux messages ; utiliser des requêtes paramétrées pour SQL et des listes d'arguments pour `subprocess`. |

---

## 5. Vérification

### Questions de compréhension

1. Pour `s = "machine_learning"`, que renvoient `s[0:7]`, `s[-8:]` et `s[::2]` ?
2. Pourquoi le code `name = "  Alice  "; name.strip(); print(repr(name))` affiche-t-il encore `'  Alice  '` ?
3. Comment afficher `f1 = 0.87654` sous la forme `F1 = 87.65%` à l'aide d'une seule *f-string* ?

### Mini-exercice pratique

Modifie [`exercises/string_manipulation.py`](exercises/string_manipulation.py) :
1. Ajoute une fonction `parse_checkpoint_name(filename: str) -> tuple[str, str]` qui, à partir d'un nom comme `"resnet50_epoch12.pt"`, extrait le nom du modèle (`"resnet50"`) et le numéro d'époque (`"12"`) à l'aide de `.endswith()`, `.replace()` ou `.split()` et du *slicing*.
2. Teste-la dans `if __name__ == "__main__":` et affiche le résultat avec une *f-string* bien formatée.

---

## 6. À retenir

- Les chaînes (`str`) sont des **séquences immuables** : toute méthode renvoie une **nouvelle** chaîne qu'il faut réaffecter.
- L'indexation commence à `0` (et `-1` pour la fin) ; le *slicing* `s[debut:fin:pas]` inclut `debut` et **exclut `fin`**.
- Les méthodes essentielles à connaître par cœur : `.strip()`, `.lower()`, `.replace()`, `.split()`, `.join()`, `.startswith()`, `.endswith()` et l'opérateur `in`.
- Les ***f-strings*** (`f"{val:.2f}"`, `f"{acc:.1%}"`, `f"{var=}"`) sont l'outil de référence pour formater des rapports, logs et sorties de débogage.
- Pour assembler de nombreux fragments de texte, préférer **`sep.join(liste)`** à la concaténation répétée par `+`.

---

## Références

- Documentation officielle Python 3 — *Text Sequence Type — `str`* : https://docs.python.org/3/library/stdtypes.html#text-sequence-type-str
- Documentation officielle Python 3 — *Format Specification Mini-Language* : https://docs.python.org/3/library/string.html#format-specification-mini-language
- PEP 498 — *Literal String Interpolation* (f-strings) : https://peps.python.org/pep-0498/
