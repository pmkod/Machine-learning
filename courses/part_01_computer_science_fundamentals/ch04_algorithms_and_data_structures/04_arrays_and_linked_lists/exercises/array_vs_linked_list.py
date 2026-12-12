"""Comparaison pratique entre tableau dynamique (list) et liste simplement chaînée.

Implémente une liste chaînée minimale en Python pur pour visualiser les pointeurs
et compare le coût des insertions en tête et des accès par indice.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class Node:
    """Noeud d'une liste simplement chaînée."""

    value: int
    next: Optional[Node] = None


class SinglyLinkedList:
    """Liste simplement chaînée avec pointeur vers la tête."""

    def __init__(self) -> None:
        self.head: Optional[Node] = None
        self.size: int = 0

    def prepend(self, value: int) -> None:
        """Insertion en tête en O(1)."""
        self.head = Node(value=value, next=self.head)
        self.size += 1

    def get(self, index: int) -> int:
        """Accès par indice en O(n) : nécessite de suivre les pointeurs."""
        if index < 0 or index >= self.size:
            raise IndexError("Indice hors limites")
        current = self.head
        for _ in range(index):
            assert current is not None
            current = current.next
        assert current is not None
        return current.value

    def to_list(self) -> list[int]:
        """Convertit la liste chaînée en liste Python pour l'affichage."""
        result: list[int] = []
        current = self.head
        while current is not None:
            result.append(current.value)
            current = current.next
        return result


if __name__ == "__main__":
    # 1. Démonstration structurelle
    linked = SinglyLinkedList()
    for val in (10, 20, 30):
        linked.prepend(val)
    print(f"Contenu de la liste chaînée après prepend(10, 20, 30) : {linked.to_list()}")
    print(f"Accès à l'indice 1 : {linked.get(1)}\n")

    # 2. Comparaison des temps sur n = 10 000 insertions en tête
    n = 10_000
    t0 = time.perf_counter()
    py_list: list[int] = []
    for i in range(n):
        py_list.insert(0, i)  # O(n) à chaque insertion -> O(n^2) au total
    t_list_prepend = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    ll = SinglyLinkedList()
    for i in range(n):
        ll.prepend(i)  # O(1) à chaque insertion -> O(n) au total
    t_ll_prepend = (time.perf_counter() - t0) * 1000

    # 3. Comparaison de l'accès aléatoire au milieu (1 000 lectures)
    t0 = time.perf_counter()
    for _ in range(1_000):
        _ = py_list[n // 2]  # O(1)
    t_list_get = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    for _ in range(1_000):
        _ = ll.get(n // 2)  # O(n)
    t_ll_get = (time.perf_counter() - t0) * 1000

    print(f"Insertions en tête ({n} éléments) :")
    print(f"  - list.insert(0, x)  : {t_list_prepend:7.2f} ms")
    print(f"  - LinkedList.prepend : {t_ll_prepend:7.2f} ms")
    print(f"1 000 accès à l'indice central ({n // 2}) :")
    print(f"  - list[i]            : {t_list_get:7.3f} ms")
    print(f"  - LinkedList.get(i)  : {t_ll_get:7.2f} ms")
