# 1.5. Le cycle de vie d'un projet Machine Learning

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 1 — Introduction à l'intelligence artificielle
- **Point du sommaire** : `1.5. Le cycle de vie d'un projet Machine Learning` (`sources/table_of_contents.md`)

---

## 1. Intuition

Construire un système de Machine Learning n'est pas un processus linéaire où l'on entraîne un modèle une fois pour toutes : c'est une **boucle itérative continue**.

Un modèle qui fonctionnait bien en janvier peut devenir mauvais en septembre parce que le comportement des utilisateurs change, que les prix évoluent ou qu'un capteur en amont a été recalibré. Le **cycle de vie d'un projet ML** structure toutes les étapes — depuis la formulation du problème métier jusqu'à la surveillance en production — afin d'éviter les erreurs coûteuses (résoudre le mauvais problème, évaluer de manière biaisée, déployer sans contrôle ni surveillance).

---

## 2. Explication structurée

### Vue d'ensemble du cycle de vie (boucle itérative)

```text
  +--------------------------------------------------------------------+
  |                                                                    |
  v                                                                    |
[1. Cadrage métier] -> [2. Données & EDA] -> [3. Préparation & Split]  |
                                                       |               |
                                                       v               |
[7. Monitoring & Drift] <- [6. Déploiement] <- [5. Évaluation] <- [4. Modélisation]
```

Ce schéma prolonge la méthodologie historique **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*) en y intégrant explicitement les enjeux modernes de déploiement et de surveillance continue (**MLOps**).

### Détail des 7 étapes clés

1. **Cadrage métier et métriques**
   - Définir précisément le problème, les utilisateurs finaux et vérifier si le ML est nécessaire.
   - Distinguer la **métrique métier** (ex. : taux de fraude bloquée sans bloquer de clients légitimes) de la **métrique ML offline** (ex. : précision/rappel, MAE, ROC-AUC).
   - Fixer les contraintes opérationnelles : latence maximale, budget, fréquence de mise à jour, exigences réglementaires.

2. **Collecte et exploration des données (EDA — *Exploratory Data Analysis*)**
   - Vérifier la disponibilité, la fraîcheur, les biais et la qualité des sources.
   - Explorer les distributions, valeurs manquantes, doublons, déséquilibres de classes et anomalies.

3. **Préparation et séparation des données**
   - Nettoyer et transformer les variables (*preprocessing* / *feature engineering*).
   - Séparer strictement les données en trois ensembles :
     - **Train** : sert uniquement à ajuster les paramètres du modèle ;
     - **Validation** : sert à comparer des modèles et régler les hyperparamètres ;
     - **Test** : conservé à l'écart et utilisé **en dernier** pour estimer la performance réelle sur des données inédites.
   - Règle d'or : toute transformation calculée sur les données (moyenne, normalisation, encodage) doit être **ajustée uniquement sur le `train`** pour éviter la **fuite de données (*data leakage*)**.

4. **Baseline simple et itérations de modélisation**
   - Construire d'abord une **baseline** triviale (ex. : prédire la moyenne ou la classe majoritaire, ou une règle métier simple). Sans baseline, un score n'a aucun point de référence.
   - Itérer progressivement vers des modèles plus expressifs en enregistrant chaque expérience (paramètres, version des données, métriques).

5. **Évaluation rigoureuse et analyse d'erreurs**
   - Ne pas s'arrêter au score global : analyser les pires erreurs, les sous-groupes (*slicing*) et les cas limites.
   - Vérifier la robustesse avant toute mise en production.

6. **Déploiement**
   - Choisir le mode adapté : **batch** (prédictions calculées périodiquement et stockées) ou **temps réel** (API d'inférence).
   - Limiter le risque via des déploiements progressifs : *shadow mode* (le modèle tourne en parallèle sans impacter les utilisateurs) ou *canary release* (déploiement sur un petit pourcentage du trafic).

7. **Monitoring, maintenance et réentraînement**
   - Surveiller à la fois la santé technique (latence, taux d'erreur, mémoire) et la qualité statistique :
     - **Data drift** : la distribution des données d'entrée $P(X)$ change (ex. : nouveaux profils d'utilisateurs).
     - **Concept drift** : la relation entre entrées et cible $P(Y \mid X)$ évolue (ex. : changement brutal d'habitudes d'achat ou nouvelle technique de fraude).
   - Déclencher une analyse ou un réentraînement dès qu'une dérive significative est détectée.

---

## 3. Pratique / Code

Le script [`exercises/mini_ml_lifecycle.py`](exercises/mini_ml_lifecycle.py) exécute un cycle de vie ML miniature de bout en bout en Python standard sur un jeu synthétique `(surface_m2, prix_k_euros)` :
1. séparation `train` / `validation` / `test` ;
2. évaluation d'une baseline simple (prédire la moyenne du `train`) ;
3. entraînement d'une régression linéaire uniquement sur le `train` ;
4. sélection sur `validation`, puis évaluation finale sur `test` ;
5. détection d'un *data drift* en production.

```python
# 1. Séparation train / validation / test (sans fuite de données)
train_set = [DATASET[i] for i in (0, 2, 3, 5, 6, 8, 9, 11)]
val_set = [DATASET[i] for i in (1, 7)]
test_set = [DATASET[i] for i in (4, 10)]

# 2. Baseline simple : prédire toujours la moyenne du train
train_mean_price = sum(y for _, y in train_set) / len(train_set)
val_targets = [y for _, y in val_set]
baseline_val_mae = mae(val_targets, [train_mean_price] * len(val_set))

# 3. Modèle linéaire entraîné uniquement sur train
slope, intercept = fit_linear_regression(train_set)
linear_val_preds = [slope * x + intercept for x, _ in val_set]
linear_val_mae = mae(val_targets, linear_val_preds)

# 4. Évaluation finale sur le jeu de test (une seule fois, après sélection)
test_targets = [y for _, y in test_set]
linear_test_preds = [slope * x + intercept for x, _ in test_set]
linear_test_mae = mae(test_targets, linear_test_preds)

# 5. Monitoring en production : détection d'un changement de distribution des surfaces
train_surfaces = [x for x, _ in train_set]
prod_surfaces = [110.0, 125.0, 140.0]
drift_alert = detect_input_drift(train_surfaces, prod_surfaces)
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch01_intro_to_ai/05_ml_project_lifecycle/exercises/mini_ml_lifecycle.py"
```

Sortie vérifiée :

```text
Baseline (moyenne) - MAE validation : 65.00 k€
Modèle linéaire    - MAE validation : 1.01 k€ (prix = 4.37*surface + 7.30)
Modèle sélectionné - MAE test       : 0.99 k€
Alerte de data drift en production  : True
```

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Fuite de données (*data leakage*)** | Le modèle « triche » en utilisant une information indisponible au moment de la prédiction réelle ; le score offline est artificiellement excellent mais s'effondre en production. | Séparer `train` / `val` / `test` avant toute transformation statistique et vérifier la disponibilité temporelle de chaque variable. |
| **Évaluer en boucle sur le jeu de test** | À force de choisir le modèle qui maximise le score sur `test`, on sur-ajuste le `test` et on perd une estimation neutre. | Utiliser `validation` (ou validation croisée) pour itérer, et ne toucher à `test` qu'en évaluation finale. |
| **Sauter l'étape de la baseline** | Impossible de savoir si un modèle complexe apporte un vrai gain par rapport à une heuristique triviale. | Toujours mesurer une baseline simple dès le premier jour du projet. |
| **Considérer le déploiement comme la fin du projet** | Sans monitoring, un modèle peut se dégrader silencieusement pendant des mois à cause du *drift*. | Mettre en place alertes, logs et stratégie de réentraînement avant la mise en production. |

---

## 5. Vérification

### Questions de compréhension

1. Quel est le rôle distinct de chacun des trois ensembles : `train`, `validation` et `test` ?
2. Quelle est la différence entre **data drift** et **concept drift** ? Donne un exemple concret pour chacun.
3. Pourquoi un modèle déployé en *shadow mode* réduit-il les risques lors d'une mise en production ?

### Mini-exercice pratique

Dans [`exercises/mini_ml_lifecycle.py`](exercises/mini_ml_lifecycle.py) :
- Teste `detect_input_drift` avec `prod_surfaces = [42.0, 48.0, 52.0]` et vérifie que l'alerte passe à `False`.
- Ajoute une fonction qui vérifie qu'il n'y a **aucun recouvrement** entre `train_set`, `val_set` et `test_set` (en utilisant des ensembles Python `set` et une assertion `assert`).

---

## 6. À retenir

- Un projet ML suit un **cycle de vie itératif** : cadrage → données → préparation → baseline & modélisation → évaluation → déploiement → monitoring.
- La **séparation stricte** `train` / `validation` / `test` et la prévention du *data leakage* conditionnent la fiabilité de toutes les métriques.
- Commencer par une **baseline simple** fournit un repère objectif et accélère le diagnostic.
- La mise en production n'est pas la fin : un modèle doit être **surveillé** (latence, qualité, *data drift*, *concept drift*) et maintenu dans le temps.

---

## Références

- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3e éd., O'Reilly) — Chapitre 2 (« End-to-End Machine Learning Project »).
- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022) — Chapitres 1, 8 et 9 (cycle de vie, *distribution shifts* et monitoring).
- Pete Chapman et al. (2000), *CRISP-DM 1.0: Step-by-step data mining guide*.
