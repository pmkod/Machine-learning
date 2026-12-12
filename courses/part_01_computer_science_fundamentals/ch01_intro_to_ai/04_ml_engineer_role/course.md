# 1.4. Le métier d'ingénieur en Machine Learning

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 1 — Introduction à l'intelligence artificielle
- **Point du sommaire** : `1.4. Le métier d'ingénieur en Machine Learning` (`sources/table_of_contents.md`)

---

## 1. Intuition

Un malentendu très fréquent chez les débutants consiste à croire qu'un ingénieur en Machine Learning (*ML Engineer*, MLE) passe 90 % de son temps à inventer des algorithmes ou à ajuster des hyperparamètres dans un notebook.

En réalité, **un modèle qui tourne uniquement sur l'ordinateur portable d'un développeur ne crée aucune valeur en production**. Le rôle de l'ingénieur ML est de construire un **système logiciel complet, fiable, reproductible et maintenable** autour du modèle : collecter des données propres, entraîner et évaluer rigoureusement, déployer le modèle à grande échelle (API ou traitement par lots) et surveiller ses performances dans le temps.

En une phrase : l'ingénieur ML se situe à l'intersection de l'**ingénierie logicielle** et de la **science des données**.

---

## 2. Explication structurée

### Positionnement par rapport aux autres métiers de la data et de l'IA

Les frontières varient selon la taille de l'entreprise (en startup, une seule personne cumule souvent plusieurs casquettes), mais les responsabilités typiques se distinguent clairement :

| Rôle | Mission principale | Livrables typiques |
| :--- | :--- | :--- |
| **Data Analyst** | Explorer et expliquer les données passées pour éclairer les décisions métier | Tableaux de bord, requêtes SQL, analyses ad hoc |
| **Data Engineer** | Concevoir et fiabiliser l'infrastructure de collecte, stockage et transformation des données | Pipelines ETL/ELT, entrepôts de données, schémas et qualité de données |
| **Data Scientist** | Formuler des hypothèses, expérimenter des modèles statistiques/ML et évaluer leur impact métier | Études exploratoires, prototypes de modèles, expériences A/B |
| **ML Engineer (MLE)** | Industrialiser les pipelines d'entraînement et d'inférence, garantir la fiabilité en production | Code modulaire testé, API d'inférence, pipelines CI/CD & MLOps, monitoring |
| **Research Scientist** | Faire avancer l'état de l'art scientifique (nouvelles architectures, théories) | Articles scientifiques, prototypes de recherche |

### La réalité des systèmes ML en production

Dans l'article de référence *Hidden Technical Debt in Machine Learning Systems* (Sculley et al., NeurIPS 2015), des ingénieurs de Google montrent que **le code de modélisation ML pur ne représente qu'une petite fraction d'un système ML réel** :

```text
+-------------------------------------------------------------------+
| Configuration | Collecte de données | Validation | Extraction     |
|-------------------------------------------------------------------|
| Gestion des ressources |   [ Code ML ]   | Infrastructure serving |
|-------------------------------------------------------------------|
| Tests & CI/CD | Suivi des métriques | Détection de dérive (drift) |
+-------------------------------------------------------------------+
```

### Les 5 piliers quotidiens d'un ingénieur ML

1. **Qualité et pipelines de données** : vérifier les schémas, gérer les valeurs manquantes, éviter les fuites de données (*data leakage*) et assurer la cohérence entre entraînement et inférence (*training-serving skew*).
2. **Modélisation pragmatique et évaluation** : établir une baseline simple, choisir des métriques alignées sur le métier, analyser les erreurs concrètes du modèle.
3. **Ingénierie logicielle** : écrire du code propre, versionné (Git), testé (tests unitaires et d'intégration), modulaire et reproductible.
4. **Déploiement et performance** : exposer le modèle (API temps réel avec contrainte de latence, ou calcul *batch* planifié), maîtriser la mémoire, le coût GPU/CPU et le versionnage des modèles.
5. **Observabilité et maintenance** : journaliser les prédictions, surveiller la latence, les erreurs d'entrée et la dégradation progressive des performances (*drift*).

---

## 3. Pratique / Code

Pour montrer la différence entre « écrire une formule de prédiction » et « construire un service d'inférence niveau ingénieur », le script [`exercises/mle_inference_service.py`](exercises/mle_inference_service.py) encapsule un modèle linéaire minimal dans un service qui :
- valide le schéma et les plages métier des entrées ;
- versionne explicitement le modèle (`MODEL_VERSION`) ;
- mesure la latence d'exécution ;
- renvoie une réponse structurée exploitable par des logs de monitoring.

```python
MODEL_VERSION = "credit_score_v1.0"


def raw_model_predict(income_k: float, debt_ratio: float) -> float:
    """Modèle linéaire simplifié qui renvoie un score de risque entre 0 et 1."""
    raw_score = 0.25 + 0.85 * debt_ratio - 0.004 * income_k
    return max(0.0, min(1.0, raw_score))


def serve_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    """Valide les entrées, exécute le modèle et journalise les métadonnées d'inférence."""
    start = time.perf_counter()

    for field in ("income_k", "debt_ratio"):
        if field not in payload:
            return {"status": "error", "reason": f"Champ manquant : {field}", "model_version": MODEL_VERSION}
        if not isinstance(payload[field], (int, float)):
            return {"status": "error", "reason": f"Type invalide pour : {field}", "model_version": MODEL_VERSION}

    income_k = float(payload["income_k"])
    debt_ratio = float(payload["debt_ratio"])

    if income_k <= 0 or not (0.0 <= debt_ratio <= 1.0):
        return {"status": "error", "reason": "Valeurs hors plage métier", "model_version": MODEL_VERSION}

    risk_score = raw_model_predict(income_k, debt_ratio)
    decision = "REFUS" if risk_score >= 0.6 else "ACCEPTATION"
    latency_ms = (time.perf_counter() - start) * 1000

    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "risk_score": round(risk_score, 3),
        "decision": decision,
        "latency_ms": round(latency_ms, 4),
    }
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch01_intro_to_ai/04_ml_engineer_role/exercises/mle_inference_service.py"
```

Sortie vérifiée :

```text
Requête #1 {'income_k': 55, 'debt_ratio': 0.25} -> {'status': 'ok', 'model_version': 'credit_score_v1.0', 'risk_score': 0.243, 'decision': 'ACCEPTATION'}
Requête #2 {'income_k': 28, 'debt_ratio': 0.7} -> {'status': 'ok', 'model_version': 'credit_score_v1.0', 'risk_score': 0.733, 'decision': 'REFUS'}
Requête #3 {'income_k': -10, 'debt_ratio': 0.3} -> {'status': 'error', 'reason': 'Valeurs hors plage métier', 'model_version': 'credit_score_v1.0'}
Requête #4 {'income_k': 45} -> {'status': 'error', 'reason': 'Champ manquant : debt_ratio', 'model_version': 'credit_score_v1.0'}
```

Remarque : sans validation préalable, la requête `#3` (`income_k = -10`) aurait silencieusement produit un score aberrant au lieu d'être rejetée proprement.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Se focaliser uniquement sur le score offline** | Un modèle +0,5 % plus précis mais 10× plus lent ou impossible à maintenir peut dégrader l'expérience utilisateur en production. | Évaluer conjointement la précision, la latence, le coût d'infrastructure et la maintenabilité. |
| **Livrer du code bloqué dans un notebook** | Les notebooks favorisent l'état caché, l'exécution hors ordre et l'absence de tests automatisés. | Utiliser les notebooks pour l'exploration, puis factoriser le code de production en modules Python testés. |
| **Oublier la validation des entrées en inférence** | Un changement de format en amont (champ manquant, unité modifiée) provoque des prédictions silencieusement fausses. | Valider explicitement les schémas, types et plages de valeurs avant chaque prédiction. |
| **Ne pas versionner modèles et données** | Impossible de reproduire un bug en production ou de revenir à une version stable (*rollback*). | Associer chaque prédiction à une version de modèle, de code et de jeu de données. |

---

## 5. Vérification

### Questions de compréhension

1. Quelle est la principale différence de responsabilité entre un Data Scientist et un ML Engineer dans une équipe structurée ?
2. Que signifie l'expression *training-serving skew* (décalage entre entraînement et inférence) et pourquoi est-ce dangereux en production ?
3. Pourquoi est-il utile d'inclure `model_version` dans la réponse ou les logs d'un service d'inférence ?

### Mini-exercice pratique

Modifie [`exercises/mle_inference_service.py`](exercises/mle_inference_service.py) pour :
- rejeter explicitement les booléens (`True` / `False`), car en Python `isinstance(True, int)` vaut `True` !
- ajouter une 5e requête de test `{"income_k": True, "debt_ratio": 0.2}` et vérifier qu'elle renvoie bien `status: "error"`.

---

## 6. À retenir

- Le métier d'ingénieur ML combine **fondamentaux d'ingénierie logicielle** (code propre, tests, déploiement, monitoring) et **maîtrise du Machine Learning**.
- Le code du modèle lui-même n'est qu'une petite partie d'un système ML en production.
- Un bon ingénieur ML optimise la **fiabilité de bout en bout** (qualité des données, reproductibilité, latence, coût, observabilité) et pas seulement un score sur un jeu d'essai.
- La validation stricte des entrées et le versionnage des modèles évitent les pannes silencieuses en production.

---

## Références

- D. Sculley et al. (2015), *Hidden Technical Debt in Machine Learning Systems*, Advances in Neural Information Processing Systems (NeurIPS 2015).
- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022) — Chapitre 1 (« Overview of Machine Learning Systems »).
- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3e éd., O'Reilly) — Chapitre 2 (« End-to-End Machine Learning Project »).
