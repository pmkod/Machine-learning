"""Comparaison de asyncio, ThreadPoolExecutor et ProcessPoolExecutor (point 3.39).

Illustre le choix du bon modèle de concurrence selon la nature de la tâche :
- I/O-bound (attente réseau/disque) -> asyncio ou threading
- CPU-bound (calcul intensif)       -> multiprocessing
"""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def simulate_blocking_io(task_id: int, delay: float = 0.08) -> str:
    """Simule une opération d'entrée/sortie bloquante (appel API, lecture disque)."""
    time.sleep(delay)
    return f"batch_{task_id}_ok"


async def simulate_async_io(task_id: int, delay: float = 0.08) -> str:
    """Simule une opération d'entrée/sortie asynchrone non bloquante."""
    await asyncio.sleep(delay)
    return f"batch_{task_id}_ok"


def cpu_heavy_task(n: int) -> int:
    """Tâche purement CPU : calcule la somme des carrés jusqu'à n."""
    total = 0
    for i in range(n):
        total += i * i
    return total


async def run_async_io_demo(num_tasks: int) -> tuple[list[str], float]:
    """Exécute plusieurs tâches I/O en concurrence avec asyncio.gather."""
    start = time.perf_counter()
    results = await asyncio.gather(
        *(simulate_async_io(i) for i in range(num_tasks))
    )
    elapsed = time.perf_counter() - start
    return list(results), elapsed


def main() -> None:
    num_io_tasks = 4

    # 1. I/O séquentiel (référence)
    t0 = time.perf_counter()
    seq_results = [simulate_blocking_io(i) for i in range(num_io_tasks)]
    seq_time = time.perf_counter() - t0

    # 2. I/O avec asyncio
    async_results, async_time = asyncio.run(run_async_io_demo(num_io_tasks))

    # 3. I/O avec ThreadPoolExecutor
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=num_io_tasks) as executor:
        thread_results = list(executor.map(simulate_blocking_io, range(num_io_tasks)))
    thread_time = time.perf_counter() - t0

    assert seq_results == async_results == thread_results

    print("=== Tâches I/O-bound (4 requêtes de 80 ms) ===")
    print(f"Séquentiel         : {seq_time:.3f} s")
    print(f"asyncio.gather     : {async_time:.3f} s")
    print(f"ThreadPoolExecutor : {thread_time:.3f} s")

    # 4. CPU-bound : séquentiel vs ProcessPoolExecutor
    workloads = [2_000_000, 2_000_000, 2_000_000, 2_000_000]

    t0 = time.perf_counter()
    cpu_seq = [cpu_heavy_task(n) for n in workloads]
    cpu_seq_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as executor:
        cpu_mp = list(executor.map(cpu_heavy_task, workloads))
    cpu_mp_time = time.perf_counter() - t0

    assert cpu_seq == cpu_mp

    print("\n=== Tâches CPU-bound (4 calculs de somme des carrés) ===")
    print(f"Séquentiel          : {cpu_seq_time:.3f} s")
    print(f"ProcessPoolExecutor : {cpu_mp_time:.3f} s")
    print(f"Résultats identiques : {cpu_seq[0]}")


if __name__ == "__main__":
    main()
