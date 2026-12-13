# 2.9. Git et GitHub

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 2 — Environnement de développement
- **Point du sommaire** : `2.9. Git et GitHub` (`sources/table_of_contents.md`)

---

## 1. Intuition

Sans système de gestion de versions, tout projet finit par ressembler à `train_v1.py`, `train_v2_final.py`, `train_v2_final_OK.py`. Quand un modèle qui obtenait 91 % de précision tombe soudain à 78 %, il devient impossible de savoir exactement quelle ligne de code a causé la régression, ni de revenir proprement en arrière. À plusieurs développeurs sur les mêmes fichiers, c'est encore pire : on s'écrase mutuellement son travail.

**Git** résout ce problème en gérant un **historique complet et navigable** de votre code : il enregistre des instantanés (*commits*) datés, commentés et reliés entre eux, directement sur votre machine, ce qui permet de comparer deux versions, d'identifier précisément l'origine d'une régression et de revenir à n'importe quel état antérieur. **GitHub** (tout comme GitLab ou Bitbucket) est une **plateforme collaborative en ligne** construite autour de Git pour héberger vos dépôts, relire le code en équipe (*Pull Requests*) et automatiser les tests (*CI/CD*).

---

## 2. Explication structurée

### Ne pas confondre Git et GitHub

- **Git** est un **logiciel libre de contrôle de version distribué** installé sur votre ordinateur. Il fonctionne même sans connexion Internet.
- **GitHub** est un **service d'hébergement web** qui stocke une copie distante (*remote*) de vos dépôts Git et ajoute des fonctionnalités de collaboration : *Pull Requests* (revues de code), *Issues* (suivi de bugs/tâches) et *GitHub Actions* (automatisation).

### Les 3 zones de Git et le dépôt distant

Pour maîtriser Git sans subir ses commandes, il faut comprendre ses **trois zones locales** et le lien avec le serveur distant :

```text
[ Répertoire de travail ] --(git add)--> [ Zone de staging (Index) ] --(git commit)--> [ Dépôt local (.git/) ]
   (Working Directory)                    (Préparation du commit)                        (Historique immuable)
                                                                                                |    ^
                                                                                       git push |    | git fetch / pull
                                                                                                v    |
                                                                                        [ Dépôt distant (GitHub) ]
```

1. **Working Directory** : vos fichiers tels que vous les éditez sur votre disque.
2. **Staging Area (Index)** : la sélection précise des modifications que vous choisissez d'inclure dans le prochain commit. Elle permet de découper un gros travail en commits propres et cohérents.
3. **Dépôt local (`.git/`)** : la base de données complète de tous les commits. Chaque commit est identifié par une empreinte cryptographique (hash) calculée à partir de son contenu et de son parent.

### Branches, fusions et Pull Requests

Dans Git, une **branche** n'est pas une copie lourde de tout le dossier : c'est un **simple pointeur léger** vers un commit. Le pointeur spécial **`HEAD`** indique sur quelle branche vous travaillez actuellement.

Workflow standard en équipe :
1. Créer une branche dédiée depuis `main` : `git switch -c feat/add-feature-scaling`.
2. Faire un ou plusieurs commits atomiques et testés.
3. Pousser la branche sur GitHub : `git push -u origin feat/add-feature-scaling`.
4. Ouvrir une **Pull Request (PR)** pour relire les différences (`diff`), exécuter les tests automatisés et fusionner proprement dans `main`.

### Commandes essentielles au quotidien

| Commande | Rôle |
| :--- | :--- |
| `git status` | Voir les fichiers modifiés, suivis ou en zone de staging |
| `git diff` | Inspecter ligne par ligne les modifications non encore ajoutées au staging |
| `git add <fichier>` | Ajouter un fichier (ou des blocs avec `-p`) à la zone de staging |
| `git commit -m "Message"` | Enregistrer un instantané dans l'historique local |
| `git log --oneline --graph` | Visualiser l'historique compact et les branches |
| `git switch -c <branche>` | Créer une nouvelle branche et basculer dessus |
| `git pull` / `git push` | Récupérer les commits distants / envoyer vos commits locaux |

### Spécificités Git pour le Machine Learning

Git est conçu pour le **code source (fichiers texte)**, pas pour les gros fichiers binaires. Dans un projet ML :
- Créez toujours un fichier **`.gitignore`** dès l'initialisation pour exclure `.venv/`, `__pycache__/`, `.env` (secrets), les jeux de données (`data/`), les checkpoints (`*.pt`, `*.ckpt`, `*.h5`, `*.pkl`) et les logs d'entraînement.
- Pour versionner des datasets volumineux ou des poids de modèles, utilisez des outils dédiés comme **DVC (Data Version Control)**, **Git LFS** ou un stockage objet cloud (S3, GCS) référencé par métadonnées.

---

## 3. Pratique / Code

Pour comprendre concrètement le fonctionnement interne de Git (zone de staging, empreinte cryptographique immuable, pointeurs de branches et `HEAD`), le script [`exercises/git_workflow_simulator.py`](exercises/git_workflow_simulator.py) implémente un mini-dépôt Git en mémoire.

```python
import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class Commit:
    commit_id: str
    message: str
    parent: str | None
    snapshot: dict[str, str]
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/09_git_and_github/exercises/git_workflow_simulator.py"
```

Sortie réelle vérifiée :

```text
Branche active (HEAD) : feat/tune-lr
Pointeurs de branches : {'main': 'c76af32', 'feat/tune-lr': '0e28f79'}
Historique (git log)  :
  * 0e28f79 - Tune learning rate to 0.003 (fichiers: ['.gitignore', 'train.py'])
  * c76af32 - Initial commit: baseline training script (fichiers: ['.gitignore', 'train.py'])
```

**Ce que cet exemple montre :**
- Lorsque l'on crée la branche `feat/tune-lr` et que l'on y fait un commit, seul le pointeur `feat/tune-lr` avance (`0e28f79`) ; `main` reste intact sur le commit initial (`c76af32`).
- Chaque commit contient un lien vers son `parent` (`0e28f79 -> c76af32`), formant une chaîne vérifiable : modifier le moindre caractère du passé changerait son empreinte `commit_id`.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Commiter des secrets (`.env`, clés API)** | Même si vous supprimez la clé dans le commit suivant, elle reste lisible dans l'historique Git. | Mettre `.env` dans `.gitignore` dès le début ; en cas de fuite, **révoquer immédiatement** la clé compromise. |
| **Versionner des datasets ou poids de modèles dans Git** | Le dépôt atteint vite plusieurs gigaoctets, ralentit chaque `git clone` et dépasse les limites de GitHub. | Exclure les gros binaires via `.gitignore` et utiliser DVC, Git LFS ou un stockage cloud. |
| **Commits fourre-tout (`"update"`, `"fix"`) sur `main`** | Historique impossible à auditer et retour arrière (`git revert`) périlleux. | Travailler sur des branches courtes, faire des commits atomiques avec des messages explicites décrivant le *pourquoi*. |
| **Utiliser `git push --force` sur une branche partagée** | Réécrit l'historique distant et peut écraser les commits de vos collègues. | Sur `main`, annuler proprement avec `git revert` ; sur une branche personnelle uniquement, préférer `--force-with-lease`. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la différence entre **Git** et **GitHub** ? Pouvez-vous utiliser Git sans GitHub ?
2. À quoi sert la **zone de staging** (`git add`) alors que les fichiers sont déjà enregistrés sur votre disque ?
3. Pourquoi est-il dangereux de supprimer une clé API dans un nouveau commit après l'avoir poussée par erreur sur GitHub, et quelle est la seule vraie mesure de sécurité à prendre ?

### Mini-exercice pratique

Modifiez [`exercises/git_workflow_simulator.py`](exercises/git_workflow_simulator.py) pour ajouter une méthode `switch_branch(self, branch_name: str) -> None` qui permet de basculer sur une branche **existante** :
- si `branch_name` n'existe pas dans `self.branches`, levez une `ValueError` ;
- si `self.staging_area` n'est pas vide, refusez le changement de branche en levant une `RuntimeError` (pour éviter de perdre ou mélanger des modifications en cours) ;
- testez dans le bloc `if __name__ == "__main__":` le retour sur `"main"` et vérifiez que `repo.log()` n'affiche plus que le commit initial.

---

## 6. À retenir

- **Git** est un gestionnaire de versions distribué local ; **GitHub** est une plateforme d'hébergement et de collaboration construite autour de Git.
- Le workflow local repose sur trois zones : **Working Directory** → **Staging Area** (`git add`) → **Dépôt local** (`git commit`), synchronisé avec le distant via `git push` / `git pull`.
- Une **branche** est un pointeur léger vers un commit : utilisez toujours une branche dédiée et une Pull Request plutôt que de pousser directement sur `main`.
- Dans un projet ML, un **`.gitignore`** rigoureux est obligatoire pour ne jamais commiter `.venv/`, secrets, datasets lourds ou poids de modèles.
- Des commits atomiques et des messages clairs rendent vos expériences traçables et réversibles.

---

## Références

- Scott Chacon & Ben Straub, *Pro Git* (2e éd., Apress) — Chapitres 1 à 3 : https://git-scm.com/book/fr/v2
- Documentation officielle Git : https://git-scm.com/docs
- Documentation officielle GitHub : https://docs.github.com/
