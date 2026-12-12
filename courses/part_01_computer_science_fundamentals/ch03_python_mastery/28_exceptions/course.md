# 3.28. Gestion des exceptions (`try`, `except`, `else`, `finally`) et levée d'erreurs (`raise`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3E : Fichiers et erreurs
- **Point du sommaire** : `3.28. Gestion des exceptions (try, except, else, finally) et levée d'erreurs (raise)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Un programme qui ne fonctionne que lorsque toutes les entrées sont parfaites est fragile. Dans la réalité d'un pipeline ML, un fichier CSV peut être absent, une colonne peut contenir `"N/A"` à la place d'un nombre, un fichier JSON peut être tronqué ou un hyperparamètre (`learning_rate = -0.5`) peut être absurde.

Sans gestion d'erreurs, votre programme s'arrête brutalement avec une trace brute — ou pire, si vous masquez les erreurs sans discernement, il continue en produisant des résultats silencieusement faux. Les **exceptions** offrent un mécanisme structuré pour **signaler** qu'une opération ne peut pas continuer normalement (`raise`) et **réagir** au bon endroit du programme (`try / except / else / finally`).

---

## 2. Explication structurée

### Flux complet d'un bloc `try / except / else / finally`

```text
try:
    # Code susceptible de lever une exception (le plus ciblé possible)
except TypeErreur as exc:
    # Exécuté UNIQUEMENT si TypeErreur est levée dans `try`
else:
    # Exécuté UNIQUEMENT si AUCUNE exception n'a été levée dans `try`
finally:
    # Exécuté DANS TOUS LES CAS (succès, erreur gérée ou non gérée)
```

Pourquoi utiliser **`else`** ?
Placer le code qui dépend du succès dans `else` plutôt que dans `try` évite d'intercepter accidentellement une exception venue d'une étape ultérieure. Le bloc `try` reste ainsi minimal et précis.

Pourquoi utiliser **`finally`** ?
Pour libérer une ressource ou journaliser une fin d'étape quoi qu'il arrive (fermer une connexion, nettoyer un fichier temporaire, restaurer un état). Pour les fichiers, `with` reste toutefois plus idiomatique.

### Exceptions standards les plus fréquentes en Python / ML

| Exception | Quand elle survient | Exemple concret |
| :--- | :--- | :--- |
| `FileNotFoundError` | Fichier ou dossier introuvable | Charger `data/train.csv` inexistant |
| `ValueError` | Bon type, mais valeur invalide | `float("N/A")` ou `learning_rate <= 0` |
| `TypeError` | Opération sur un type incompatible | Additionner `int` et `str` |
| `KeyError` | Clé absente d'un dictionnaire | `row["colonne_inexistante"]` |
| `IndexError` | Indice hors limites d'une séquence | `liste[10]` sur une liste de 3 éléments |
| `ZeroDivisionError` | Division par zéro | Calculer une moyenne sur une liste vide |
| `json.JSONDecodeError` | Syntaxe JSON invalide (sous-classe de `ValueError`) | Accolade fermante manquante |

### Lever une erreur volontairement avec `raise` et chaîner les causes (`from`)

En tant qu'ingénieur, il vaut souvent mieux **échouer tôt et clairement** (*fail fast*) que laisser une donnée corrompue se propager dans un entraînement :

- **Lever une exception standard** :
  ```python
  if learning_rate <= 0:
      raise ValueError(f"learning_rate doit être > 0, reçu : {learning_rate}")
  ```
- **Créer une exception métier** : hériter de `Exception` ou d'une sous-classe pertinente (`class ConfigValidationError(ValueError): pass`) permet à l'appelant de distinguer précisément une erreur de configuration d'un autre bug.
- **Chaîner les exceptions (`raise ... from exc`)** : lorsqu'on transforme une erreur technique (ex. `JSONDecodeError`) en erreur métier (`ConfigValidationError`), `from exc` conserve la cause d'origine dans `__cause__` et dans la trace d'erreur pour faciliter le débogage.

### Deux philosophies : LBYL vs EAFP

- **LBYL** (*Look Before You Leap*) : vérifier avant d'agir (`if path.exists(): ...`). Utile pour valider des entrées utilisateur ou des hyperparamètres.
- **EAFP** (*Easier to Ask for Forgiveness than Permission*) : tenter l'opération et gérer l'exception (`try: ... except FileNotFoundError: ...`). Très idiomatique en Python, car elle évite les conditions de concurrence (*race conditions* : un fichier peut disparaître entre `if path.exists()` et `open(path)`).

---

## 3. Pratique / Code

Cet exemple implémente un chargeur de configuration d'entraînement qui valide le fichier, chaîne une erreur JSON en exception métier `ConfigValidationError`, vérifie l'intervalle de `learning_rate`, puis démontre le comportement exact de `try / except / else / finally` sur 4 scénarios.

Le fichier exécutable se trouve dans [`exercises/exceptions_demo.py`](exercises/exceptions_demo.py).

```python
import json
from pathlib import Path
import tempfile


class ConfigValidationError(ValueError):
    """Erreur métier levée lorsqu'une configuration ML est invalide."""


def load_training_config(config_path: Path) -> dict[str, float]:
    """Charge et valide une configuration d'entraînement JSON."""
    if not config_path.exists():
        raise FileNotFoundError(f"Fichier de configuration introuvable : {config_path.name}")

    try:
        raw_text = config_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"JSON mal formé dans {config_path.name}") from exc

    learning_rate = data.get("learning_rate")
    if not isinstance(learning_rate, (int, float)) or not (0 < learning_rate <= 1):
        raise ConfigValidationError(
            f"learning_rate invalide ({learning_rate!r}) : doit être dans ]0, 1]."
        )

    return {"learning_rate": float(learning_rate)}


def run_check(label: str, path: Path) -> None:
    """Illustre le cycle complet try / except / else / finally."""
    print(f"\n--- Test : {label} ---")
    try:
        config = load_training_config(path)
    except FileNotFoundError as exc:
        print(f"[ERREUR FICHIER] {exc}")
    except ConfigValidationError as exc:
        print(f"[ERREUR CONFIG] {exc}")
        if exc.__cause__ is not None:
            print(f"  Cause technique : {type(exc.__cause__).__name__}")
    else:
        print(f"[SUCCÈS] Configuration valide : {config}")
    finally:
        print("[FINALLY] Fin de la vérification.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)

        valid_path = root / "valid.json"
        valid_path.write_text('{"learning_rate": 0.01}', encoding="utf-8")

        broken_json_path = root / "broken.json"
        broken_json_path.write_text('{"learning_rate": 0.01', encoding="utf-8")

        bad_lr_path = root / "bad_lr.json"
        bad_lr_path.write_text('{"learning_rate": -0.5}', encoding="utf-8")

        missing_path = root / "missing.json"

        run_check("configuration valide", valid_path)
        run_check("fichier absent", missing_path)
        run_check("JSON corrompu", broken_json_path)
        run_check("hyperparamètre invalide", bad_lr_path)
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/28_exceptions/exercises/exceptions_demo.py"
```

Sortie réelle vérifiée :

```text

--- Test : configuration valide ---
[SUCCÈS] Configuration valide : {'learning_rate': 0.01}
[FINALLY] Fin de la vérification.

--- Test : fichier absent ---
[ERREUR FICHIER] Fichier de configuration introuvable : missing.json
[FINALLY] Fin de la vérification.

--- Test : JSON corrompu ---
[ERREUR CONFIG] JSON mal formé dans broken.json
  Cause technique : JSONDecodeError
[FINALLY] Fin de la vérification.

--- Test : hyperparamètre invalide ---
[ERREUR CONFIG] learning_rate invalide (-0.5) : doit être dans ]0, 1].
[FINALLY] Fin de la vérification.
```

**Ce que cet exemple montre :**
- Le bloc `else` ne s'exécute que sur le premier cas (configuration valide), tandis que `finally` s'exécute dans les 4 cas.
- Sur le JSON corrompu, `raise ConfigValidationError(...) from exc` fournit un message métier clair tout en préservant la cause technique (`JSONDecodeError`).

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **`except:` nu (ou `except Exception: pass`)** | Avale silencieusement des bugs (`NameError`, `TypeError`) et même `KeyboardInterrupt` (`Ctrl+C`) pour `except:` nu. | Toujours cibler des exceptions précises (`except (ValueError, KeyError) as exc:`) et journaliser ou propager l'erreur. |
| **Mettre 50 lignes dans un seul bloc `try`** | Impossible de savoir quelle ligne a levé l'exception ; risque de capturer une erreur involontaire. | Limiter le bloc `try` à l'opération risquée exacte et placer la suite dans `else`. |
| **Intercepter les exceptions dans le mauvais ordre** | Mettre `except ValueError:` avant `except ConfigValidationError:` (sous-classe) rend le second bloc inaccessible. | Toujours placer les exceptions les plus **spécifiques** avant les plus générales. |
| **Oublier `from exc` lors d'une re-levée d'erreur** | On perd le contexte technique d'origine, rendant le diagnostic en production beaucoup plus long. | Utiliser `raise MonErreur(...) from exc` pour préserver la chaîne causale. |
| **Ne pas valider les invariants critiques** | Un `learning_rate = -0.5` ou un dataset vide peut faire diverger un modèle après des heures de calcul. | Appliquer le principe *fail fast* : valider les entrées tôt et lever `ValueError` avec un message explicite. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre placer une instruction à la fin du bloc `try` et la placer dans le bloc `else` ?
2. Pourquoi `except:` sans type d'exception est-il fortement déconseillé (en particulier vis-à-vis de `KeyboardInterrupt` et `SystemExit`) ?
3. Dans `exceptions_demo.py`, que se passerait-il si l'on passait `{"learning_rate": true}` en JSON ? (Indice : en Python, `bool` hérite de `int`.) Comment corriger cette validation ?

### Mini-exercice pratique

Modifie [`exercises/exceptions_demo.py`](exercises/exceptions_demo.py) pour :
1. Refuser explicitement les booléens pour `learning_rate` (`isinstance(learning_rate, bool)`).
2. Valider un second paramètre optionnel `"batch_size"` (par défaut `32`) qui doit être un entier strictement positif (`int`, non `bool`, `>= 1`), sinon lever `ConfigValidationError`.
3. Ajouter deux tests dans `if __name__ == "__main__":` (un avec `learning_rate: true` et un avec `batch_size: 0`) et vérifier que les deux lèvent bien `ConfigValidationError`.

---

## 6. À retenir

- **`try / except`** capture et traite des erreurs **spécifiques** sans masquer les bugs inattendus.
- **`else`** s'exécute uniquement si le bloc `try` réussit ; **`finally`** s'exécute toujours (succès ou échec).
- **`raise`** permet d'échouer tôt (*fail fast*) avec des messages clairs dès qu'une donnée ou un hyperparamètre est invalide.
- Utilisez **`raise NouvelleErreur(...) from exc`** pour conserver la cause technique lors de la traduction en exception métier.
- Ne jamais écrire `except: pass` : une erreur ignorée silencieusement dans un pipeline ML est presque toujours plus grave qu'un arrêt explicite.

---

## Références

- Documentation officielle Python — *Errors and Exceptions* : https://docs.python.org/3/tutorial/errors.html
- Documentation officielle Python — *Built-in Exceptions* (hiérarchie complète des exceptions) : https://docs.python.org/3/library/exceptions.html
- PEP 3134 — *Exception Chaining and Embedded Tracebacks* : https://peps.python.org/pep-3134/
