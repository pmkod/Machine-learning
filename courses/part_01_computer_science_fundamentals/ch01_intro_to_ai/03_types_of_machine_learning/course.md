# 1.3. Les différents types d'apprentissage automatique

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 1 — Introduction à l'intelligence artificielle
- **Point du sommaire** : `1.3. Les différents types d'apprentissage automatique` (`sources/table_of_contents.md`)

---

## 1. Intuition

Tous les problèmes de Machine Learning ne se ressemblent pas, car **le type de retour (signal d'apprentissage)** dont on dispose change complètement selon la situation :

- Parfois, on dispose de la valeur cible attendue (étiquette ou *label*) pour chaque exemple d'entraînement (ex. : des milliers d'e-mails déjà étiquetés *spam* ou *non-spam*). Le modèle ajuste ses paramètres en mesurant l'écart entre ses prédictions et ces étiquettes connues : c'est l'**apprentissage supervisé**.
- Parfois, on ne dispose d'aucune étiquette cible, mais on cherche à découvrir des groupes ou des structures statistiques dans les données (ex. : regrouper des clients aux comportements similaires) : c'est l'**apprentissage non supervisé**.
- Parfois, un agent interagit avec un environnement et reçoit seulement une récompense ou une pénalité après coup (ex. : gagner ou perdre une partie, optimiser un bras robotique) : c'est l'**apprentissage par renforcement**.

Identifier le bon type d'apprentissage est la première décision de modélisation d'un projet ML.

---

## 2. Explication structurée

### 1. Apprentissage supervisé (*Supervised Learning*)

On fournit au modèle des paires $(x, y)$ où $x$ représente les variables d'entrée (*features*) et $y$ la cible attendue (*label* ou *target*). L'objectif est d'apprendre une fonction $f$ telle que $f(x) \approx y$ sur de nouvelles données.

Deux grandes sous-tâches dominent :
- **Classification** : $y$ est une catégorie discrète (ex. : *fraude / légitime*, *chat / chien / oiseau*, *priorité basse / moyenne / haute*).
- **Régression** : $y$ est une valeur numérique continue (ex. : prix d'un logement en euros, consommation électrique de demain, temps de livraison estimé).

### 2. Apprentissage non supervisé (*Unsupervised Learning*)

On fournit uniquement des entrées $x$, **sans étiquettes $y$**. Le modèle cherche des régularités intrinsèques :
- **Clustering (regroupement)** : partitionner les données en groupes homogènes (ex. : segmentation de clientèle).
- **Réduction de dimension** : compresser un grand nombre de variables en quelques axes synthétiques tout en préservant l'essentiel de l'information (ex. : visualisation, débruitage).
- **Détection d'anomalies** : repérer des observations très éloignées du comportement habituel (ex. : panne industrielle, intrusion réseau).

### 3. Apprentissage par renforcement (*Reinforcement Learning*, RL)

Un **agent** observe un **état** $s$ de son environnement, choisit une **action** $a$, et reçoit une **récompense** $r$ (positive ou négative) ainsi qu'un nouvel état $s'$. Son objectif est d'apprendre une **politique** (*policy*) qui maximise la somme des récompenses cumulées à long terme.

```text
                action (a)
             +--------------+
             |              v
        [ Agent ]     [ Environnement ]
             ^              |
             +--------------+
       nouvel état (s') + récompense (r)
```

Le cœur du RL est le compromis **exploration / exploitation** : tester de nouvelles actions potentiellement meilleures (*explorer*) vs répéter les actions déjà connues comme rentables (*exploiter*).

### 4. Apprentissage semi-supervisé et auto-supervisé

Deux paradigmes hybrides jouent un rôle majeur dans les systèmes modernes :
- **Semi-supervisé** : on combine un petit jeu de données étiquetées (coûteux à annoter, ex. : radiographies annotées par des médecins) avec un grand volume de données non étiquetées.
- **Auto-supervisé (*Self-Supervised Learning*)** : le modèle fabrique lui-même ses propres étiquettes à partir des données brutes — par exemple, **prédire le mot suivant** dans une phrase (principe central du pré-entraînement des grands modèles de langage) ou reconstruire une partie masquée d'une image.

### Tableau comparatif

| Paradigme | Données en entrée | Signal d'apprentissage | Exemples d'usage |
| :--- | :--- | :--- | :--- |
| **Supervisé** | $(x, y)$ étiquetés | Écart entre prédiction $\hat{y}$ et vraie cible $y$ | Prédiction de prix, détection de spam, diagnostic assisté |
| **Non supervisé** | $x$ uniquement | Structure interne (similarité, variance, densité) | Segmentation clients, réduction de dimension, anomalies |
| **Renforcement** | Interactions séquentielles $(s, a, r, s')$ | Récompense cumulée (souvent différée) | Jeux (Go, échecs), robotique, contrôle thermique de data centers |
| **Auto-supervisé** | Données brutes $x$ | Cibles dérivées automatiquement de $x$ | Pré-entraînement de LLM, représentations d'images ou d'audio |

---

## 3. Pratique / Code

Le script [`exercises/ml_paradigms_demo.py`](exercises/ml_paradigms_demo.py) illustre en Python standard les trois grands paradigmes sur des exemples miniatures :
1. un classifieur supervisé 1-plus proche voisin (*1-NN*) ;
2. un regroupement non supervisé en 2 clusters (K-means 1D) ;
3. une sélection d'action par récompense moyenne (bandit simplifié, brique de base du RL).

```python
def supervised_1nn(train_data: list[tuple[float, str]], query: float) -> str:
    """Apprentissage supervisé : prédit l'étiquette du point d'entraînement le plus proche."""
    nearest_x, nearest_label = min(train_data, key=lambda item: abs(item[0] - query))
    return nearest_label


def unsupervised_kmeans_1d(values: list[float], iterations: int = 5) -> dict[str, list[float]]:
    """Apprentissage non supervisé : regroupe des valeurs non étiquetées en 2 clusters."""
    c1, c2 = min(values), max(values)
    cluster_1: list[float] = []
    cluster_2: list[float] = []

    for _ in range(iterations):
        cluster_1 = [v for v in values if abs(v - c1) <= abs(v - c2)]
        cluster_2 = [v for v in values if abs(v - c1) > abs(v - c2)]
        if cluster_1:
            c1 = sum(cluster_1) / len(cluster_1)
        if cluster_2:
            c2 = sum(cluster_2) / len(cluster_2)

    return {"cluster_bas": cluster_1, "cluster_haut": cluster_2}


def reinforcement_value_update(rewards_by_action: dict[str, list[float]]) -> str:
    """Apprentissage par renforcement (bandit simplifié) : choisit l'action de récompense moyenne maximale."""
    estimated_values = {
        action: sum(rewards) / len(rewards)
        for action, rewards in rewards_by_action.items()
    }
    return max(estimated_values, key=estimated_values.get)  # type: ignore[arg-type]
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch01_intro_to_ai/03_types_of_machine_learning/exercises/ml_paradigms_demo.py"
```

Sortie vérifiée :

```text
[Supervisé] Cas 4.2 mm -> prédiction : malin
[Non supervisé] Clusters découverts : {'cluster_bas': [12.0, 15.5, 18.0], 'cluster_haut': [82.0, 89.5, 95.0]}
[Renforcement] Meilleure action estimée : stratégie_B
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Choisir du non supervisé alors qu'on a des étiquettes** | L'évaluation d'un clustering est ambiguë et ne garantit pas que les groupes correspondent à l'objectif métier. | Si la cible existe et est mesurable, privilégier un problème supervisé clairement évaluable. |
| **Sous-estimer le coût de l'étiquetage** | Collecter des labels fiables en supervisé demande souvent du temps d'experts humains et un protocole d'annotation strict. | Chiffrer le coût d'annotation dès le cadrage ; envisager le semi-supervisé ou le *transfer learning* si les labels sont rares. |
| **Utiliser le RL sur un problème statique** | Le RL est instable, très gourmand en interactions et complexe à déboguer quand il n'y a pas de décision séquentielle réelle. | Réserver le RL aux décisions séquentielles avec récompense différée et environnement simulable ou testable sans risque. |
| **Confondre classification et régression** | Une mauvaise formulation entraîne un choix de fonction de perte et de métriques inadapté. | Vérifier la nature de la cible : catégorie discrète (classification) vs quantité continue (régression). |

---

## 5. Vérification

### Questions de compréhension

1. Associe chaque cas au bon paradigme (et précise classification ou régression si supervisé) :
   - a) Prédire le nombre de vélos loués demain dans une station.
   - b) Regrouper des articles de presse par thématique sans disposer de catégories prédéfinies.
   - c) Entraîner un agent à équilibrer un pendule inversé via des points attribués à chaque seconde d'équilibre.
2. Pourquoi l'apprentissage non supervisé est-il généralement plus difficile à évaluer objectivement que l'apprentissage supervisé ?
3. En quoi l'apprentissage auto-supervisé permet-il de contourner le coût élevé de l'annotation manuelle ?

### Mini-exercice pratique

Dans [`exercises/ml_paradigms_demo.py`](exercises/ml_paradigms_demo.py) :
- Ajoute une troisième action `"stratégie_C": [1.0, 1.0, 1.0]` dans `observed_rewards` et vérifie le changement de sortie.
- Ajoute une valeur extrême `500.0` dans `unlabeled_baskets` et observe comment les deux clusters de `unsupervised_kmeans_1d` se réorganisent. Que cela t'apprend-il sur la sensibilité de K-means aux valeurs aberrantes (*outliers*) ?

---

## 6. À retenir

- Le **supervisé** apprend à partir d'exemples étiquetés $(x, y)$ et se divise principalement en **classification** (catégories) et **régression** (valeurs continues).
- Le **non supervisé** explore des données non étiquetées $x$ pour faire du clustering, de la réduction de dimension ou de la détection d'anomalies.
- Le **renforcement** optimise une séquence de décisions via des récompenses issues d'interactions avec un environnement.
- Le **semi-supervisé** et l'**auto-supervisé** exploitent de vastes volumes de données non annotées et sont au cœur des modèles de fondation modernes.
- Le choix du paradigme dépend d'abord de la **disponibilité des étiquettes** et de la **nature de la décision métier** à automatiser.

---

## Références

- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3e éd., O'Reilly) — Chapitre 1 (« Types of Machine Learning Systems »).
- Gareth James, Daniela Witten, Trevor Hastie & Robert Tibshirani, *An Introduction to Statistical Learning* (2e éd., Springer) — Chapitre 2 (« Statistical Learning »).
- Richard S. Sutton & Andrew G. Barto, *Reinforcement Learning: An Introduction* (2e éd., MIT Press) — Chapitre 1.
