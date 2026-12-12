# 2.7. Google Colab et Kaggle

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 2 — Environnement de développement
- **Point du sommaire** : `2.7. Google Colab et Kaggle` (`sources/table_of_contents.md`)

---

## 1. Intuition

Entraîner un modèle de Deep Learning ou traiter plusieurs millions de lignes sur un ordinateur portable classique atteint vite ses limites : absence de carte graphique dédiée (**GPU**), mémoire vive (**RAM**) saturée, ventilateurs au maximum et batterie vidée en quelques minutes. De plus, installer soi-même les pilotes GPU (comme CUDA) peut être long et fragile.

**Google Colab** et **Kaggle Notebooks** apportent une réponse simple : ce sont des environnements Jupyter **hébergés dans le cloud**, accessibles directement depuis votre navigateur, avec Python et les principales bibliothèques ML (NumPy, pandas, scikit-learn, PyTorch, TensorFlow) déjà préinstallées, et un accès gratuit (sous quotas) à des accélérateurs matériels (**GPU** et **TPU**).

En contrepartie, ces machines sont **éphémères** : lorsque votre session expire ou est recyclée, tout ce qui n'a pas été sauvegardé hors du disque temporaire disparaît. Savoir travailler proprement sur ces plateformes est un réflexe essentiel en ML.

---

## 2. Explication structurée

### Qu'est-ce qu'un environnement cloud éphémère ?

Lorsque vous ouvrez un notebook sur Colab ou Kaggle, la plateforme alloue temporairement un conteneur Linux sur ses serveurs :

```text
[ Votre Navigateur ] ---> [ Machine virtuelle cloud (CPU / GPU / TPU) ]
                                ├── Disque temporaire (/content ou /kaggle/working) -> effacé à la fin de session
                                └── Stockage externe persistant (Google Drive, Kaggle Datasets, GitHub, cloud)
```

Ce modèle offre trois avantages immédiats : **zéro installation locale**, **accès au matériel accéléré** et **partage en un lien**. Mais il impose une discipline stricte sur la **persistance des données** et la **reproductibilité des paquets**.

### Comparaison : Google Colab vs Kaggle Notebooks

Les deux plateformes sont complémentaires. Voici leurs principales différences (les quotas exacts évoluant régulièrement, vérifiez toujours la documentation officielle au moment de l'usage) :

| Critère | **Google Colab** | **Kaggle Notebooks** |
| :--- | :--- | :--- |
| **Écosystème natif** | Google Drive, GitHub, Google Cloud | Compétitions Kaggle, Kaggle Datasets, Kaggle Models |
| **Accès aux données** | Montage Drive (`drive.mount`), upload manuel, `git clone` | Montage direct et rapide en lecture seule dans `/kaggle/input/` |
| **Exécution hors ligne** | Session interactive (déconnexion si inactivité ; exécution en arrière-plan réservée aux offres payantes) | Mode **Save & Run All (Commit)** qui exécute le notebook de bout en bout en arrière-plan et archive les sorties |
| **Accélérateurs** | GPU / TPU (quotas dynamiques en version gratuite ; offres Pro/Pay-as-you-go) | Quotas hebdomadaires de GPU et TPU gratuits |
| **Versionnage intégré** | Historique de révisions + export vers GitHub | Versions immuables du notebook + sorties conservées par version |
| **Cas d'usage idéal** | Prototypage rapide, tutoriels, travail lié à Google Drive / GitHub | Apprentissage sur datasets publics, compétitions, benchmarks reproductibles |

### Organisation des fichiers et persistance

- **Sur Google Colab** :
  - `/content/` est le dossier de travail **éphémère**.
  - Pour sauvegarder un modèle ou des résultats entre deux sessions, on monte Google Drive (`/content/drive/MyDrive/...`) ou on pousse le code vers GitHub.
- **Sur Kaggle** :
  - `/kaggle/input/<nom-dataset>/` contient les données d'entrée en **lecture seule**.
  - `/kaggle/working/` reçoit les fichiers générés (modèles, prédictions `submission.csv`). Ils ne sont conservés durablement que si vous lancez un **Save Version** (*Save & Run All*).

### Quand choisir local, Colab/Kaggle ou un serveur cloud dédié ?

- **Machine locale** : idéal pour développer l'architecture du projet, écrire des tests unitaires, utiliser Git confortablement et travailler sur des jeux de données petits/moyens ou confidentiels.
- **Colab / Kaggle** : idéal pour apprendre, prototyper rapidement sur GPU, explorer des datasets publics ou partager une démonstration exécutable.
- **Serveur / cloud dédié (AWS, GCP, Azure, etc.)** : indispensable pour les données sensibles d'entreprise, les entraînements longs de plusieurs jours et la mise en production.

---

## 3. Pratique / Code

Une bonne pratique d'ingénieur consiste à écrire un code **portable** qui détecte automatiquement s'il tourne en local, sur Colab ou sur Kaggle, au lieu de modifier les chemins à la main à chaque changement de machine.

Le script [`exercises/runtime_probe.py`](exercises/runtime_probe.py) illustre cette détection via les variables d'environnement standards (`COLAB_RELEASE_TAG` / `COLAB_GPU` pour Colab, `KAGGLE_KERNEL_RUN_TYPE` pour Kaggle) et simule les trois cas.

```python
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class RuntimeConfig:
    environment: str
    data_dir: Path
    output_dir: Path
    is_ephemeral_disk: bool


def detect_environment(env_vars: Mapping[str, str] | None = None) -> RuntimeConfig:
    """Détecte si le code s'exécute sur Colab, Kaggle ou en local."""
    vars_map = os.environ if env_vars is None else env_vars

    if "COLAB_RELEASE_TAG" in vars_map or "COLAB_GPU" in vars_map:
        return RuntimeConfig(
            environment="google_colab",
            data_dir=Path("/content/drive/MyDrive/ml_data"),
            output_dir=Path("/content/drive/MyDrive/ml_outputs"),
            is_ephemeral_disk=True,
        )

    if "KAGGLE_KERNEL_RUN_TYPE" in vars_map:
        return RuntimeConfig(
            environment="kaggle",
            data_dir=Path("/kaggle/input"),
            output_dir=Path("/kaggle/working"),
            is_ephemeral_disk=True,
        )

    return RuntimeConfig(
        environment="local",
        data_dir=Path("data"),
        output_dir=Path("outputs"),
        is_ephemeral_disk=False,
    )
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch02_dev_environment/07_google_colab_and_kaggle/exercises/runtime_probe.py"
```

Sortie réelle vérifiée (la ligne Python/OS/CPU varie selon votre machine) :

```text
Python 3.14.7 | OS : Darwin | CPU : 16

=== Détection réelle ===
Environnement : local
  - data_dir   : data
  - output_dir : outputs
  - Disque     : persistant

=== Simulations Colab & Kaggle ===
[Simulation Colab]
Environnement : google_colab
  - data_dir   : /content/drive/MyDrive/ml_data
  - output_dir : /content/drive/MyDrive/ml_outputs
  - Disque     : éphémère (sauvegarde externe requise)
[Simulation Kaggle]
Environnement : kaggle
  - data_dir   : /kaggle/input
  - output_dir : /kaggle/working
  - Disque     : éphémère (sauvegarde externe requise)
```

**Ce que cet exemple montre :**
- En injectant `env_vars` en paramètre de `detect_environment()`, la fonction devient **facilement testable** en local sans avoir besoin de lancer une vraie session Colab ou Kaggle.
- L'utilisation de `pathlib.Path` garantit des chemins compatibles entre Linux (Colab/Kaggle), macOS et Windows.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Oublier la nature éphémère du disque** | Après une déconnexion ou fin de quota, 2 heures d'entraînement et les poids du modèle disparaissent définitivement. | Sauvegarder des *checkpoints* réguliers sur un stockage persistant (Drive, cloud, ou version Kaggle). |
| **Coder des chemins en dur** | Un chemin comme `C:\Users\moi\data.csv` casse immédiatement sur Linux (Colab/Kaggle) et chez tout collaborateur. | Centraliser les chemins via `pathlib.Path` et la détection d'environnement ou des variables d'environnement. |
| **Mettre des clés API en clair dans une cellule** | Si le notebook est partagé ou poussé sur GitHub, la clé est compromise instantanément. | Utiliser les gestionnaires de secrets natifs (**Colab Secrets**, **Kaggle Secrets**) ou des variables d'environnement. |
| **Envoyer des données confidentielles sur un notebook public** | Risque juridique et de sécurité (données clients, santé, secrets industriels). | Ne jamais charger de données sensibles sur des plateformes grand public non approuvées par l'organisation. |
| **Dépendre des versions préinstallées** | Google Colab et Kaggle mettent régulièrement à jour leurs images ; un notebook qui tournait hier peut casser demain. | Journaliser les versions critiques (`sys.version`, versions des paquets) et figer les paquets installés en début de notebook. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la principale différence entre `/kaggle/input/` et `/kaggle/working/` sur Kaggle, et que devez-vous faire pour conserver les fichiers générés dans `/kaggle/working/` ?
2. Pourquoi le fait qu'un environnement Colab ou Kaggle soit « éphémère » change-t-il la manière dont on organise la sauvegarde d'un entraînement ML ?
3. Dans quel cas vaut-il mieux développer sur votre machine locale plutôt que sur Google Colab ?

### Mini-exercice pratique

Modifiez [`exercises/runtime_probe.py`](exercises/runtime_probe.py) pour prendre en compte une surcharge par variable d'environnement `ML_OUTPUT_DIR` :
- Si `ML_OUTPUT_DIR` est définie dans `vars_map`, `output_dir` doit utiliser `Path(vars_map["ML_OUTPUT_DIR"])` quel que soit l'environnement détecté.
- Ajoutez une simulation dans le bloc `if __name__ == "__main__":` qui vérifie cette surcharge sur un environnement Kaggle simulé.

---

## 6. À retenir

- **Google Colab** et **Kaggle Notebooks** fournissent des notebooks Jupyter hébergés dans le cloud, prêts à l'emploi, avec accès gratuit (sous quotas) aux **GPU/TPU**.
- **Colab** s'intègre naturellement à Google Drive et GitHub ; **Kaggle** brille par son accès immédiat aux datasets publics, ses compétitions et son mode d'exécution en arrière-plan (*Save & Run All*).
- Les machines cloud de ces plateformes sont **éphémères** : sauvegardez toujours vos checkpoints et artefacts sur un stockage persistant.
- Écrivez un code **portable** (via `pathlib` et la détection d'environnement) et protégez toujours vos clés API avec les gestionnaires de secrets intégrés.
- Ne traitez jamais de données confidentielles d'entreprise sur des plateformes publiques non autorisées.

---

## Références

- Google Colaboratory — FAQ officielle : https://research.google.com/colaboratory/faq.html
- Kaggle — Documentation officielle des Notebooks : https://www.kaggle.com/docs/notebooks
- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3e éd., O'Reilly) — Chapitre 2 (mise en place de l'environnement et notebooks Colab).
