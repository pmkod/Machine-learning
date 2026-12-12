# 3.39. Introduction à la programmation asynchrone (`asyncio`) et au parallélisme (`threading`, `multiprocessing`)

- **Partie** : Partie 1 — Fondamentaux de l'informatique
- **Chapitre** : Chapitre 3 — Apprentissage de Python (de zéro à la maîtrise) — 3G/3H : Qualité et Projets
- **Point du sommaire** : `3.39. Introduction à la programmation asynchrone (`asyncio`) et au parallélisme (`threading`, `multiprocessing`)` (`sources/table_of_contents.md`)

---

## 1. Intuition

Imaginez un chef cuisinier seul dans sa cuisine qui doit faire bouillir de l'eau (10 minutes d'attente) et couper des légumes (5 minutes de travail actif) :
- **Exécution séquentielle** : il regarde la casserole pendant 10 minutes sans rien faire, puis coupe les légumes pendant 5 minutes. Total : 15 minutes.
- **Concurrence (`asyncio` ou `threading`)** : il met l'eau à chauffer et, *pendant que l'eau chauffe*, il coupe les légumes. Il reste un seul cuisinier, mais il ne gaspille plus son temps d'attente. Total : 10 minutes.
- **Parallélisme (`multiprocessing`)** : s'il faut couper 100 kg de légumes (travail intensif, sans temps mort), un seul cuisinier ne suffit plus : il faut embaucher **plusieurs cuisiniers** travaillant simultanément sur plusieurs planches.

En informatique et en Machine Learning, c'est exactement la même distinction entre **tâches limitées par les entrées/sorties (*I/O-bound*)** (télécharger des images, interroger une API de modèle, lire des fichiers) et **tâches limitées par le processeur (*CPU-bound*)** (prétraiter des millions de lignes, entraîner des arbres de décision en parallèle).

---

## 2. Explication structurée

### Concurrence vs Parallélisme et le rôle du GIL

- **Concurrence (*concurrency*)** : gérer plusieurs tâches en alternant entre elles dès que l'une attend une ressource externe (réseau, disque).
- **Parallélisme (*parallelism*)** : exécuter réellement plusieurs instructions **au même instant physique** sur plusieurs cœurs CPU.

En CPython (l'implémentation standard de Python), le **GIL** (*Global Interpreter Lock*) est un verrou qui n'autorise qu'un seul thread à exécuter du bytecode Python à la fois dans un même processus. Conséquence directe :
- Les **threads Python** accélèrent efficacement les opérations **I/O-bound** (car le GIL est relâché pendant les attentes réseau/disque, ou dans certaines bibliothèques C/C++ comme NumPy), mais **n'accélèrent pas le calcul pur en Python**.
- Pour du **parallélisme CPU en Python pur**, il faut utiliser **`multiprocessing`** : chaque processus possède son propre interpréteur Python et son propre GIL.

### Comparatif des 3 approches standard en Python

| Approche | Module principal | Mécanisme | Idéal pour | Limite / Coût principal |
| :--- | :--- | :--- | :--- | :--- |
| **Asynchrone** | `asyncio` | 1 thread, boucle d'événements (*event loop*), multitâche coopératif (`async`/`await`) | Grand nombre d'I/O concurrentes (appels HTTP, APIs d'inférence, websockets) | Nécessite des bibliothèques compatibles `async` ; un appel bloquant fige toute la boucle. |
| **Multithreading** | `threading` / `ThreadPoolExecutor` | Plusieurs threads partageant la même mémoire, ordonnancés par l'OS | I/O bloquantes (bibliothèques synchrones, lecture de fichiers) | Soumis au GIL pour le CPU ; risque de *race conditions* sur les données partagées. |
| **Multiprocessing** | `multiprocessing` / `ProcessPoolExecutor` | Plusieurs processus isolés sur plusieurs cœurs CPU | Calculs CPU-bound en Python pur (feature engineering, simulations) | Coût de démarrage des processus + sérialisation (`pickle`) des données échangées. |

### Comment fonctionne `asyncio`

En programmation asynchrone, une fonction définie avec `async def` est une **coroutine**. Lorsqu'elle rencontre `await ...`, elle rend volontairement la main à la **boucle d'événements** (*event loop*) le temps que l'opération externe se termine :

```text
Tâche 1 : [démarrer requête] ---(await I/O)---> [traiter réponse]
Tâche 2 :   [démarrer requête] ---(await I/O)---> [traiter réponse]
Tâche 3 :     [démarrer requête] ---(await I/O)---> [traiter réponse]
          |<------------- temps total ≈ durée d'une seule requête ------------>|
```

`asyncio.run(main())` démarre la boucle d'événements, et `asyncio.gather(...)` lance plusieurs coroutines en concurrence puis collecte leurs résultats.

L'interface haut niveau **`concurrent.futures`** (`ThreadPoolExecutor` et `ProcessPoolExecutor`) offre une API unifiée et propre (`with ... as executor: executor.map(...)`) qui évite de gérer manuellement les threads ou les queues bas niveau.

---

## 3. Pratique / Code

Le script [`exercises/concurrency_demo.py`](exercises/concurrency_demo.py) compare sur des tâches simulées :
1. 4 opérations **I/O-bound** de 80 ms : séquentiel vs `asyncio.gather` vs `ThreadPoolExecutor`.
2. 4 calculs **CPU-bound** : séquentiel vs `ProcessPoolExecutor`.

```python
async def simulate_async_io(task_id: int, delay: float = 0.08) -> str:
    """Simule une opération d'entrée/sortie asynchrone non bloquante."""
    await asyncio.sleep(delay)
    return f"batch_{task_id}_ok"


async def run_async_io_demo(num_tasks: int) -> tuple[list[str], float]:
    start = time.perf_counter()
    results = await asyncio.gather(
        *(simulate_async_io(i) for i in range(num_tasks))
    )
    return list(results), time.perf_counter() - start
```

Pour l'exécuter depuis la racine du projet :

```bash
python3 "courses/part_01_computer_science_fundamentals/ch03_python_mastery/39_async_and_parallelism/exercises/concurrency_demo.py"
```

Sortie observée (les durées exactes varient légèrement selon la machine) :

```text
=== Tâches I/O-bound (4 requêtes de 80 ms) ===
Séquentiel         : 0.330 s
asyncio.gather     : 0.081 s
ThreadPoolExecutor : 0.083 s

=== Tâches CPU-bound (4 calculs de somme des carrés) ===
Séquentiel          : 0.604 s
ProcessPoolExecutor : 0.522 s
Résultats identiques : 2666664666667000000
```

**Ce que cet exemple montre :**
- Sur les 4 tâches I/O de 80 ms, le mode séquentiel prend ~330 ms alors que `asyncio` et `ThreadPoolExecutor` terminent en ~81–83 ms (gain proche de 4x).
- Sur les tâches CPU-bound, `ProcessPoolExecutor` exploite plusieurs cœurs, mais inclut un coût fixe de création des processus (notamment sous macOS et Windows où le mode `spawn` démarre un nouvel interpréteur Python par worker). Le gain devient massif lorsque chaque tâche CPU dure plusieurs secondes.

---

## 4. Pièges courants et compromis

| Piège courant | Pourquoi c'est un problème | Bon réflexe d'ingénieur |
| :--- | :--- | :--- |
| **Appeler `time.sleep()` ou une requête bloquante dans une fonction `async def`** | Bloque toute la boucle d'événements : plus aucune autre coroutine ne progresse. | Utiliser des primitives asynchrones (`await asyncio.sleep()`, `httpx.AsyncClient`) ou déporter dans un thread via `asyncio.to_thread()`. |
| **Oublier `if __name__ == "__main__":` avec `multiprocessing`** | Sous macOS/Windows (`spawn`), chaque processus enfant réimporte le module et relance infiniment de nouveaux processus. | Toujours protéger la création d'un `ProcessPoolExecutor` ou `Process` sous `if __name__ == "__main__":`. |
| **Paralléliser de toutes petites tâches avec `multiprocessing`** | Le coût de création des processus et de sérialisation (`pickle`) dépasse le temps de calcul gagné. | Mesurer avant d'optimiser (`time.perf_counter`) et regrouper les données en lots (*chunks*) suffisamment gros. |
| **Modifier un état partagé sans verrou entre threads** | Crée des *race conditions* intermittentes et très difficiles à reproduire. | Privilégier des fonctions pures retournant un résultat (`executor.map`) ou protéger les accès partagés avec `threading.Lock`. |

---

## 5. Vérification

### Questions de compréhension

1. Pour télécharger 200 fichiers JSON depuis une API distante, choisirais-tu `asyncio` / `ThreadPoolExecutor` ou `ProcessPoolExecutor` ? Pourquoi ?
2. Pourquoi `ThreadPoolExecutor` n'accélère-t-il pas une boucle Python pure qui effectue des calculs mathématiques intensifs ?
3. Pourquoi le bloc `if __name__ == "__main__":` est-il indispensable lorsqu'on utilise `ProcessPoolExecutor` sous macOS ou Windows ?

### Mini-exercice pratique

Modifie [`exercises/concurrency_demo.py`](exercises/concurrency_demo.py) pour :
1. Passer `num_io_tasks` de `4` à `8` et observer que le temps séquentiel double (~0,65 s) tandis que `asyncio.gather` reste proche de 0,08 s.
2. Ajouter une mesure de `ThreadPoolExecutor(max_workers=4)` sur les tâches `cpu_heavy_task` et vérifier expérimentalement que le temps ne diminue pas (effet du GIL).

---

## 6. À retenir

- Distinguer avant tout la nature du goulot d'étranglement : **I/O-bound** (attente réseau/disque) vs **CPU-bound** (calcul intensif).
- **`asyncio`** excelle pour gérer efficacement un grand nombre d'opérations I/O concurrentes dans un seul thread grâce à `async`/`await`.
- **`threading` / `ThreadPoolExecutor`** convient aux opérations I/O avec des bibliothèques synchrones, mais reste limité par le **GIL** pour le calcul Python pur.
- **`multiprocessing` / `ProcessPoolExecutor`** contourne le GIL en utilisant plusieurs processus sur plusieurs cœurs CPU, au prix d'un surcoût de démarrage et de sérialisation.
- Toujours **mesurer** (`time.perf_counter`) avant et après parallélisation pour confirmer que le gain justifie la complexité ajoutée.

---

## Références

- Documentation officielle Python — Module `asyncio` (*Asynchronous I/O*).
- Documentation officielle Python — Module `concurrent.futures` (*Launching parallel tasks*).
- Documentation officielle Python — Modules `threading` et `multiprocessing` (et section *Global Interpreter Lock* du glossaire Python).
