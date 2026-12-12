# 1.6. Les domaines d'application du Machine Learning

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 1 — Introduction à l'intelligence artificielle
- **Point du sommaire** : `1.6. Les domaines d'application du Machine Learning` (`sources/table_of_contents.md`)

---

## 1. Intuition

Le Machine Learning n'est pas réservé aux laboratoires de recherche : il intervient chaque fois qu'un problème repose sur des **régularités complexes présentes dans des données**, difficiles à exprimer par des règles manuelles, et où une décision approximative mais statistiquement fiable apporte de la valeur.

Connaître les grands domaines d'application permet à un ingénieur ML d'associer rapidement un **besoin métier** à une **famille de données**, un **type de tâche** et des **contraintes opérationnelles** (latence, coût d'erreur, réglementation).

---

## 2. Explication structurée

### Panorama des grands domaines d'application

| Domaine | Nature des données | Tâches typiques | Exemples concrets |
| :--- | :--- | :--- | :--- |
| **Données tabulaires (entreprise / finance)** | Tables structurées (SQL, CSV) | Classification, régression, détection d'anomalies | Scoring de crédit, détection de fraude bancaire, prédiction d'attrition (*churn*), tarification dynamique |
| **Traitement du langage naturel (NLP)** | Texte brut, documents, dialogues | Classification de texte, extraction d'entités, traduction, recherche sémantique, génération | Filtrage de spams, résumé de documents, recherche intelligente, assistants conversationnels (LLM) |
| **Vision par ordinateur (CV)** | Images, vidéos | Classification d'image, détection d'objets, segmentation, OCR | Contrôle qualité en usine, aide au diagnostic médical (radiologie), lecture automatique de documents, conduite assistée |
| **Systèmes de recommandation** | Historiques d'interactions utilisateurs × items + métadonnées | Classement (*ranking*), prédiction d'affinité | Recommandation de films, musiques, produits e-commerce ou articles d'apprentissage |
| **Séries temporelles et prévision** | Mesures ordonnées dans le temps | Prévision (*forecasting*), détection d'anomalies temporelles | Prévision de demande énergétique, gestion de stocks, maintenance prédictive sur capteurs industriels |
| **Audio et parole** | Signaux sonores | Reconnaissance vocale (ASR), synthèse vocale (TTS), classification sonore | Sous-titrage automatique, transcription de réunions, détection de défauts acoustiques |
| **Robotique et contrôle** | États de capteurs, actions séquentielles | Contrôle, planification, RL | Bras robotiques industriels, logistique en entrepôt, optimisation énergétique de data centers |

### Comment savoir si un problème est un bon candidat au Machine Learning ?

Avant de lancer un projet ML, un ingénieur vérifie quatre critères simples :

1. **Présence de motifs (*patterns*) apprenables** : il existe une relation statistique entre les entrées disponibles et ce qu'on cherche à prédire (on ne prédit pas un tirage de loterie purement aléatoire).
2. **Règles manuelles insuffisantes ou trop coûteuses** : si 10 lignes de code déterministe résolvent le problème, le ML est inutile.
3. **Données disponibles et représentatives** : on dispose (ou on peut collecter) des données suffisamment propres, légales et proches des conditions d'usage réelles.
4. **Tolérance à l'erreur maîtrisable** : tout modèle ML fait des erreurs. Le système doit prévoir un filet de sécurité (seuil de confiance, validation humaine *human-in-the-loop*, règle de repli) adapté à la criticité du domaine (une mauvaise recommandation de film n'a pas le même coût qu'un faux négatif médical).

---

## 3. Pratique / Code

Pour illustrer un domaine emblématique — les **systèmes de recommandation** — le script [`exercises/content_recommender.py`](exercises/content_recommender.py) implémente un moteur de recommandation minimal basé sur le contenu (*content-based filtering*). Chaque article est représenté par un vecteur numérique de thèmes, et l'on mesure sa proximité avec le profil de l'utilisateur via la **similarité cosinus**.

```python
import math

CATALOG: dict[str, list[float]] = {
    "Intro à Python": [1.0, 0.2, 0.1, 0.4],
    "Algèbre linéaire pour le ML": [0.2, 0.9, 1.0, 0.0],
    "Construire une API web": [0.7, 0.1, 0.0, 1.0],
    "Fondamentaux du Machine Learning": [0.5, 1.0, 0.7, 0.0],
}


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Calcule la similarité cosinus entre deux vecteurs (entre 0 et 1 ici)."""
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def recommend(user_profile: list[float], catalog: dict[str, list[float]], top_k: int = 2) -> list[tuple[str, float]]:
    """Retourne les top_k éléments les plus proches du profil utilisateur."""
    scored = [
        (title, cosine_similarity(user_profile, features))
        for title, features in catalog.items()
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]
```

Exécution depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch01_intro_to_ai/06_ml_application_domains/exercises/content_recommender.py"
```

Sortie vérifiée :

```text
Top recommandations pour le profil [python=0.4, ml=1.0, math=0.8, web=0.0] :
  1. Fondamentaux du Machine Learning (similarité = 0.994)
  2. Algèbre linéaire pour le ML (similarité = 0.975)
  3. Intro à Python (similarité = 0.461)
```

Ce principe de représentation vectorielle et de similarité est le socle commun aux moteurs de recommandation, à la recherche sémantique en NLP et aux bases vectorielles modernes.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Appliquer le ML à un problème purement déterministe** | Introduit des erreurs statistiques là où une formule exacte donne 100 % de fiabilité (ex. : calcul de TVA). | Réserver le ML aux problèmes complexes, bruités ou évolutifs où les règles exactes échouent. |
| **Sous-estimer l'asymétrie du coût d'erreur** | Un faux positif et un faux négatif n'ont presque jamais le même impact (ex. : fraude, santé, modération). | Définir les coûts d'erreur avec les experts métier et ajuster les seuils de décision en conséquence. |
| **Ignorer les enjeux d'éthique, de biais et de conformité** | Les données historiques peuvent refléter des biais discriminatoires ou contenir des données personnelles sensibles (RGPD, AI Act). | Auditer les performances par sous-groupes, minimiser les données personnelles et documenter les limites du système. |
| **Confondre corrélation et causalité** | Un modèle prédictif capte des associations statistiques, pas nécessairement une relation de cause à effet. | Ne pas interpréter automatiquement une variable prédictive comme un levier d'action causal sans validation expérimentale. |

---

## 5. Vérification

### Questions de compréhension

1. Cite deux domaines où les données sont majoritairement **structurées (tabulaires)** et deux domaines où elles sont **non structurées**.
2. Pourquoi la détection de fraude bancaire nécessite-t-elle souvent une combinaison de modèles ML et de règles métier (ou de revue humaine) ?
3. Donne un exemple de problème où une erreur de type « faux négatif » coûte beaucoup plus cher qu'un « faux positif ».

### Mini-exercice pratique

Dans [`exercises/content_recommender.py`](exercises/content_recommender.py) :
- Ajoute un nouvel article `"Déploiement d'un modèle ML en API"` avec un vecteur de ton choix `[python, ml, math, web]`.
- Crée un second profil utilisateur orienté développement web (`[0.8, 0.1, 0.0, 1.0]`) et affiche le top 2 recommandé pour chacun des deux profils.

---

## 6. À retenir

- Le Machine Learning s'applique à des domaines variés : **données tabulaires**, **NLP**, **vision par ordinateur**, **recommandation**, **séries temporelles**, **audio** et **robotique**.
- Un problème est un bon candidat au ML lorsqu'il existe des **motifs apprenables**, des **données représentatives**, une insuffisance des règles manuelles et un **coût d'erreur maîtrisable**.
- La représentation numérique des objets sous forme de **vecteurs** est une brique transversale à presque tous les domaines du ML.
- L'impact métier, l'asymétrie des erreurs, la vie privée et les biais font partie intégrante de la conception d'une application ML.

---

## Références

- Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (3e éd., O'Reilly) — Chapitre 1 (« Examples of Applications »).
- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022) — Chapitre 1 (« When to Use Machine Learning »).
- Charu C. Aggarwal, *Recommender Systems: The Textbook* (Springer, 2016) — Chapitre 1 (Introduction aux systèmes de recommandation).
