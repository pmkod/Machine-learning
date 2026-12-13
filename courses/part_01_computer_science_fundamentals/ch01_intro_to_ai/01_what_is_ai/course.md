# 1.1. Qu'est-ce que l'intelligence artificielle ?

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 1 — Introduction à l'intelligence artificielle
- **Point du sommaire** : `1.1. Qu'est-ce que l'intelligence artificielle ?` (`sources/table_of_contents.md`)

---

## 1. Intuition

Un programme informatique classique exécute une séquence d'instructions déterministes écrite par un humain : *« si l'utilisateur clique ici, ouvre cette fenêtre »*. Il exécute fidèlement des instructions, mais il ne prend pas de décisions face à des situations nouvelles ou ambiguës.

L'**intelligence artificielle (IA)** consiste à concevoir des systèmes informatiques capables d'accomplir des tâches qui, lorsqu'elles sont réalisées par des humains, demandent habituellement de l'intelligence : percevoir un environnement, raisonner, planifier, prendre des décisions, comprendre le langage ou apprendre à partir d'expériences.

Le point essentiel à comprendre dès le départ : **l'IA n'est pas une technologie unique** (et ne se résume pas à ChatGPT ou aux réseaux de neurones). C'est un **domaine entier de l'informatique** qui regroupe aussi bien des règles logiques écrites à la main, des algorithmes de recherche de chemin (comme un GPS) que des modèles qui apprennent à partir de données.

---

## 2. Explication structurée

### Les 4 grandes approches pour définir l'IA

Dans l'ouvrage de référence *Artificial Intelligence: A Modern Approach* (Stuart Russell & Peter Norvig), les définitions de l'IA sont classées selon deux axes :
- **Pensée vs Action** : cherche-t-on à reproduire le raisonnement interne ou seulement le comportement observable ?
- **Humain vs Rationnel** : la référence est-elle l'être humain (qui peut se tromper) ou un idéal logique/mathématique (faire le meilleur choix possible compte tenu de l'information disponible) ?

| | **Référence : Humain** | **Référence : Rationnel** |
| :--- | :--- | :--- |
| **Pensée (raisonnement)** | **Penser comme un humain** : modéliser la cognition humaine (sciences cognitives). | **Penser rationnellement** : appliquer les lois de la logique formelle pour déduire des conclusions valides. |
| **Action (comportement)** | **Agir comme un humain** : se comporter de façon indiscernable d'un humain (approche du *test de Turing*, 1950). | **Agir rationnellement** : choisir l'action qui maximise l'atteinte d'un objectif donné (**approche moderne dominante**). |

### La notion clé en ingénierie : l'agent rationnel

En pratique, les ingénieurs s'appuient surtout sur la 4e définition : **l'agent rationnel**. Un agent est un système qui suit une boucle simple :

```text
[ Environnement ] --(perception / capteurs)--> [ Agent IA (décision) ] --(action / effecteurs)--> [ Environnement ]
```

- **Perception** : ce que le système reçoit en entrée (une température, une image, un e-mail, un état de plateau d'échecs).
- **Décision** : la logique (règles, algorithme de recherche ou modèle appris) qui choisit la meilleure action selon un objectif mesurable.
- **Action** : la sortie produite (allumer le chauffage, classer l'e-mail comme spam, jouer un coup).

### Deux grandes familles historiques

1. **L'IA symbolique (ou à base de règles)** : des experts humains codent explicitement les connaissances et les règles (`si ... alors ...`). Exemple : un système expert médical des années 1980 ou un moteur de règles bancaires.
2. **L'IA statistique / par apprentissage (Machine Learning)** : au lieu d'écrire les règles à la main, on fournit des données au système pour qu'il découvre lui-même les régularités. C'est ce que nous approfondirons au point `1.2`.

### IA faible (ANI) vs IA générale (AGI)

Il est important de distinguer deux notions souvent mélangées dans les médias :

- **IA faible / étroite (*Artificial Narrow Intelligence*, ANI)** : un système spécialisé dans une tâche précise ou un ensemble limité de tâches (traduire un texte, détecter une fraude, recommander un film, jouer aux échecs). **Toutes les IA déployées aujourd'hui en production sont des IA faibles**, même les grands modèles de langage très polyvalents.
- **IA générale (*Artificial General Intelligence*, AGI)** : un système hypothétique capable d'apprendre et d'accomplir n'importe quelle tâche intellectuelle au moins aussi bien qu'un être humain, avec une grande capacité d'adaptation. Elle reste un sujet de recherche ouvert et n'existe pas aujourd'hui.

### Repères historiques essentiels

- **1950 — Alan Turing** publie *Computing Machinery and Intelligence* et propose le « jeu de l'imitation » (connu sous le nom de **test de Turing**) pour évaluer si une machine peut manifester un comportement intelligent.
- **1956 — Conférence de Dartmouth** : John McCarthy, Marvin Minsky, Nathaniel Rochester et Claude Shannon organisent l'atelier considéré comme l'acte de naissance officiel du domaine et du terme *Artificial Intelligence*.
- **Années 1970–1980** : essor des systèmes experts (IA symbolique), suivi de périodes de ralentissement (« hivers de l'IA ») lorsque les limites des règles manuelles apparaissent.
- **Depuis les années 2000–2010** : essor du Machine Learning puis du Deep Learning, porté par la disponibilité de grands volumes de données, la puissance de calcul (GPU) et des avancées algorithmiques.

---

## 3. Pratique / Code

Pour rendre concrète la notion d'**agent rationnel** (sans encore utiliser de Machine Learning), voici un exemple minimal d'agent à règles : un thermostat intelligent.

Le fichier exécutable se trouve dans [`exercises/rule_based_agent.py`](exercises/rule_based_agent.py).

```python
from typing import Literal

Action = Literal["CHAUFFER", "REFROIDIR", "NE_RIEN_FAIRE"]


def thermostat_agent(
    temperature_c: float,
    target_c: float = 21.0,
    tolerance_c: float = 0.5,
) -> Action:
    """Choisit une action à partir de la température perçue."""
    if temperature_c < target_c - tolerance_c:
        return "CHAUFFER"
    if temperature_c > target_c + tolerance_c:
        return "REFROIDIR"
    return "NE_RIEN_FAIRE"


if __name__ == "__main__":
    for temp in [18.5, 20.8, 21.2, 23.0]:
        print(f"Température mesurée : {temp:4.1f} °C -> Action : {thermostat_agent(temp)}")
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch01_intro_to_ai/01_what_is_ai/exercises/rule_based_agent.py"
```

Sortie attendue :

```text
Température mesurée : 18.5 °C -> Action : CHAUFFER
Température mesurée : 20.8 °C -> Action : NE_RIEN_FAIRE
Température mesurée : 21.2 °C -> Action : NE_RIEN_FAIRE
Température mesurée : 23.0 °C -> Action : REFROIDIR
```

**Ce que cet exemple montre :**
- Pour un problème simple où la relation entre entrée et décision est parfaitement connue, un agent à règles est **prévisible, rapide, explicable et facile à tester**.
- Maintenant, imaginez écrire à la main des `if / else` pour détecter si une photo contient un chat ou si un e-mail est un spam (les spammeurs changent sans cesse leurs formulations) : le nombre de règles explose et le système devient impossible à maintenir. **C'est précisément cette limite qui motive le Machine Learning.**

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Confondre IA et Machine Learning** | On oublie que des règles simples, des heuristiques ou des algorithmes de recherche font partie de l'ensemble d'outils disponibles. | Commencer par vérifier si un problème nécessite vraiment de l'apprentissage ou si une règle déterministe suffit. |
| **Anthropomorphisme** | Prêter des intentions, une conscience ou une « compréhension humaine » à un modèle mène à surestimer sa fiabilité. | Considérer un système d'IA comme un outil mathématique et logiciel avec des limites mesurables. |
| **Mettre de l'IA partout (sur-ingénierie)** | Un système d'IA coûte plus cher à développer, évaluer et maintenir qu'un code classique, et introduit de l'incertitude. | Utiliser la solution la plus simple qui répond au besoin métier (*KISS* / baselines simples d'abord). |

---

## 5. Vérification

### Questions de compréhension

1. Pourquoi dit-on que la définition « agir rationnellement » est plus utile en ingénierie que « penser comme un humain » ?
2. Un algorithme GPS qui calcule l'itinéraire le plus court entre deux villes relève-t-il de l'IA ? Utilise-t-il nécessairement du Machine Learning ?
3. Donne un exemple de problème où une IA à règles explicites est préférable à du Machine Learning, et un exemple inverse.

### Mini-exercice pratique

Modifie [`exercises/rule_based_agent.py`](exercises/rule_based_agent.py) pour ajouter une deuxième perception à `thermostat_agent` : un booléen `window_open: bool = False`.
- Si la fenêtre est ouverte (`window_open=True`), l'agent doit toujours renvoyer `"NE_RIEN_FAIRE"` pour éviter de gaspiller de l'énergie.
- Teste ton agent sur au moins 4 cas différents (y compris fenêtre ouverte avec température basse).

---

## 6. À retenir

- L'**intelligence artificielle** est un domaine large de l'informatique visant à créer des systèmes capables de percevoir, raisonner et décider pour atteindre un objectif.
- L'approche moderne en ingénierie repose sur l'**agent rationnel** : percevoir → décider → agir pour optimiser une mesure de performance.
- L'IA ne se résume pas au Machine Learning : elle inclut aussi les systèmes à règles et les algorithmes de recherche.
- Toutes les IA actuelles sont des **IA faibles (ANI)**, spécialisées, et non des IA générales (AGI).
- En ingénierie, on ne choisit pas l'IA par effet de mode : on évalue si une règle simple suffit avant d'introduire de la complexité.

---

## Références

- Stuart Russell & Peter Norvig, *Artificial Intelligence: A Modern Approach* (4e éd.) — Chapitre 1 (« Introduction »).
- Alan M. Turing (1950), *Computing Machinery and Intelligence*, Mind, 59(236), 433–460.
