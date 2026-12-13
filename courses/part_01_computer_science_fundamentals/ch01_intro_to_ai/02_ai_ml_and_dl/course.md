# 1.2. Intelligence artificielle, Machine Learning et Deep Learning

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 1 — Introduction à l'intelligence artificielle
- **Point du sommaire** : `1.2. Intelligence artificielle, Machine Learning et Deep Learning` (`sources/table_of_contents.md`)

---

## 1. Intuition

Dans le langage courant et les médias, les termes **intelligence artificielle (IA)**, **Machine Learning (ML)** et **Deep Learning (DL)** sont souvent utilisés comme des synonymes. En ingénierie, ils désignent pourtant trois ensembles hiérarchiques inclus les uns dans les autres :

```text
+---------------------------------------------------------------+
| Intelligence Artificielle (IA)                                |
|  Tout système capable de décider, raisonner ou percevoir      |
|  +---------------------------------------------------------+  |
|  | Machine Learning (ML)                                   |  |
|  |  Systèmes qui apprennent des règles à partir de données |  |
|  |  +---------------------------------------------------+  |  |
|  |  | Deep Learning (DL)                                |  |  |
|  |  |  Réseaux de neurones profonds qui apprennent      |  |  |
|  |  |  eux-mêmes leurs représentations (features)       |  |  |
|  |  +---------------------------------------------------+  |  |
|  +---------------------------------------------------------+  |
+---------------------------------------------------------------+
```

- L'**IA** est le grand objectif : automatiser des comportements intelligents (même avec de simples règles `if / else`).
- Le **Machine Learning** est une sous-famille de l'IA où l'on ne code plus les règles à la main : on laisse un algorithme ajuster des paramètres à partir d'exemples.
- Le **Deep Learning** est une sous-famille du Machine Learning fondée sur des réseaux de neurones à plusieurs couches, capables d'apprendre directement sur des données brutes complexes (images, texte, audio).

---

## 2. Explication structurée

### Du paradigme classique au Machine Learning

La différence fondamentale entre la programmation traditionnelle et le Machine Learning réside dans ce que l'on fournit à l'ordinateur et ce qu'il produit :

```text
Programmation classique :
  [ Règles écrites à la main ] + [ Données ]  --->  [ Réponses ]

Machine Learning :
  [ Données ] + [ Réponses attendues ]        --->  [ Règles / Modèle appris ]
  (puis en inférence : [ Modèle appris ] + [ Nouvelles données ] ---> [ Prédictions ])
```

Selon la définition classique de Tom Mitchell (1997), un programme apprend d'une expérience $E$ vis-à-vis d'une tâche $T$ et d'une mesure de performance $P$ si sa performance sur $T$, mesurée par $P$, s'améliore avec l'expérience $E$.

### Machine Learning classique vs Deep Learning : le rôle des caractéristiques (*features*)

En **Machine Learning classique** (régression linéaire, arbres de décision, forêts aléatoires, *gradient boosting*, SVM), l'ingénieur joue un rôle central dans le ***feature engineering*** : il conçoit manuellement les variables pertinentes à fournir au modèle (par exemple, pour détecter un spam : nombre de liens, présence de certains mots, ratio de majuscules).

En **Deep Learning**, un réseau de neurones composé de nombreuses couches apprend automatiquement une **hiérarchie de représentations** à partir de données brutes :
- sur une image, les premières couches détectent des contours et textures, les couches intermédiaires des formes (oreilles, roues), et les couches profondes des objets complets ;
- sur du texte, le modèle apprend des représentations vectorielles du sens et du contexte des mots.

### Tableau comparatif orienté ingénierie

| Critère | IA symbolique (règles) | ML classique | Deep Learning |
| :--- | :--- | :--- | :--- |
| **Source des règles** | Écrites manuellement par des experts | Apprises sur des *features* conçues par l'humain | Apprises de bout en bout (y compris les *features*) |
| **Type de données privilégié** | Connaissances structurées, logique formelle | Données **tabulaires** (CSV, SQL, métriques métier) | Données **non structurées** (images, texte, audio, vidéo) |
| **Volume de données requis** | Aucun ou très faible | Faible à moyen (centaines à centaines de milliers de lignes) | Élevé (souvent des milliers à des milliards d'exemples, ou modèles pré-entraînés) |
| **Coût de calcul** | Très faible (CPU standard) | Faible à modéré (CPU suffisant dans la majorité des cas) | Élevé (GPU / TPU souvent nécessaires à l'entraînement) |
| **Interprétabilité** | Très élevée (règles explicites) | Moyenne à élevée (coefficients, arbres, importance de variables) | Faible (modèle peu interprétable / opaque, outils d'explicabilité nécessaires) |
| **Exemples typiques** | Moteur de règles fiscales, calcul d'itinéraire | Scoring de crédit, prédiction de *churn*, détection de fraude | Vision par ordinateur, traduction automatique, LLM |

### Un fait essentiel en production

Sur des **données tabulaires** (tables clients, transactions, capteurs structurés), le Deep Learning n'est pas systématiquement supérieur : des modèles de ML classique comme les arbres boostés (*gradient boosting*) sont souvent plus rapides, plus simples à régler et au moins aussi performants.

---

## 3. Pratique / Code

Pour illustrer concrètement le passage d'une **règle écrite à la main** au **Machine Learning**, le script [`exercises/rules_vs_ml_threshold.py`](exercises/rules_vs_ml_threshold.py) compare un seuil fixé arbitrairement par un humain et un seuil appris automatiquement sur des exemples étiquetés de spams.

```python
from typing import Iterable


TRAIN_EMAILS: list[tuple[int, int]] = [
    (0, 0), (1, 0), (1, 0), (2, 0), (2, 0),
    (3, 1), (4, 1), (5, 1), (6, 1), (7, 1),
]

TEST_EMAILS: list[tuple[int, int]] = [
    (0, 0), (2, 0), (3, 1), (4, 1), (5, 1),
]


def predict_with_threshold(suspicious_words: int, threshold: int) -> int:
    """Prédit 1 (spam) si le nombre de mots suspects >= seuil, sinon 0."""
    return 1 if suspicious_words >= threshold else 0


def accuracy(dataset: Iterable[tuple[int, int]], threshold: int) -> float:
    """Calcule la proportion de prédictions correctes."""
    items = list(dataset)
    correct = sum(
        1 for count, label in items if predict_with_threshold(count, threshold) == label
    )
    return correct / len(items)


def learn_best_threshold(train_data: list[tuple[int, int]]) -> int:
    """Apprend le seuil qui maximise l'exactitude sur les données d'entraînement."""
    candidate_thresholds = range(0, max(count for count, _ in train_data) + 2)
    return max(candidate_thresholds, key=lambda t: accuracy(train_data, t))
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch01_intro_to_ai/02_ai_ml_and_dl/exercises/rules_vs_ml_threshold.py"
```

Sortie vérifiée :

```text
Seuil manuel : 5
  Exactitude (train) : 80%
  Exactitude (test)  : 60%
Seuil appris : 3
  Exactitude (train) : 100%
  Exactitude (test)  : 100%
```

**Ce que cet exemple montre :**
- La fonction `predict_with_threshold` est la même dans les deux cas : ce qui change, c'est **comment le paramètre `threshold` est obtenu** (intuition humaine vs optimisation sur des données).
- On évalue toujours le paramètre appris sur un jeu **séparé** (`TEST_EMAILS`) pour vérifier qu'il généralise au-delà des exemples déjà vus.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Choisir le Deep Learning par défaut** | Entraînement plus coûteux, besoin de plus de données, débogage et interprétation plus difficiles sans gain garanti sur données tabulaires. | Commencer par une règle simple ou un modèle de ML classique (baseline) avant d'envisager un réseau profond. |
| **Confondre « plus complexe » et « meilleur »** | Un modèle complexe sur un petit jeu de données risque surtout de mémoriser le bruit (*overfitting*). | Adapter la capacité du modèle à la nature et au volume des données disponibles. |
| **Négliger la qualité des données** | Ni le ML classique ni le DL ne compensent des étiquettes fausses ou des variables incohérentes (*garbage in, garbage out*). | Inspecter, nettoyer et documenter les données avant d'itérer sur l'architecture du modèle. |
| **Ignorer les contraintes d'explicabilité** | Dans certains secteurs (banque, santé, juridique), il faut pouvoir justifier une décision auprès d'un auditeur ou d'un utilisateur. | Prendre en compte l'interprétabilité dès le choix de la famille de modèles. |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi dit-on que tout Deep Learning est du Machine Learning, mais que tout Machine Learning n'est pas du Deep Learning ?
2. Quelle est la différence principale entre le rôle de l'ingénieur sur les *features* en ML classique par rapport au Deep Learning ?
3. Pour prédire si un client risque de résilier son abonnement à partir d'une table SQL de 15 000 clients (ancienneté, montant mensuel, tickets support), commencerais-tu par du ML classique ou par un réseau de neurones profond ? Justifie.

### Mini-exercice pratique

Modifie [`exercises/rules_vs_ml_threshold.py`](exercises/rules_vs_ml_threshold.py) en ajoutant deux exemples bruités dans `TRAIN_EMAILS` : `(4, 0)` (un e-mail légitime contenant 4 mots suspects) et `(2, 1)` (un spam discret avec seulement 2 mots suspects).
- Relance le script et observe le seuil appris ainsi que l'exactitude sur `train` et sur `test`.
- Que constates-tu sur la possibilité d'atteindre 100 % d'exactitude avec une seule variable ?

---

## 6. À retenir

- **IA ⊃ ML ⊃ DL** : l'IA est le domaine général, le ML apprend à partir de données, et le DL utilise des réseaux de neurones profonds.
- Le Machine Learning inverse la logique de la programmation classique : il produit un modèle à partir de données et d'exemples de résultats.
- Le **ML classique** excelle sur les données tabulaires et repose beaucoup sur le *feature engineering* ; le **Deep Learning** excelle sur les données non structurées (image, texte, audio) grâce à l'apprentissage automatique de représentations.
- Le choix entre règles, ML classique et Deep Learning est un **compromis d'ingénierie** (type de données, volume, coût de calcul, latence, explicabilité).
- En pratique, on démarre toujours par la solution la plus simple capable d'établir une **baseline** mesurable.

---

## Références

- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3e éd., O'Reilly) — Chapitre 1 (« The Machine Learning Landscape »).
- Ian Goodfellow, Yoshua Bengio & Aaron Courville, *Deep Learning* (MIT Press, 2016) — Chapitre 1 (« Introduction »).
- Tom M. Mitchell, *Machine Learning* (McGraw-Hill, 1997) — Définition formelle de l'apprentissage.
- Stuart Russell & Peter Norvig, *Artificial Intelligence: A Modern Approach* (4e éd.) — Chapitre 1 & Chapitre 19.
