"""Arbres et graphes en Python pur : arbre de décision minimal et parcours BFS/DFS.

Illustre deux structures non linéaires fondamentales en informatique et en ML :
1. Un arbre binaire (structure d'un arbre de décision simple).
2. Un graphe représenté par liste d'adjacence, parcouru en largeur (BFS) et en profondeur (DFS).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class DecisionNode:
    """Noeud d'un arbre de décision binaire minimal."""

    feature: Optional[str] = None
    threshold: Optional[float] = None
    left: Optional[DecisionNode] = None   # branche <= threshold
    right: Optional[DecisionNode] = None  # branche > threshold
    prediction: Optional[str] = None      # renseigné uniquement sur les feuilles

    def predict(self, sample: dict[str, float]) -> str:
        """Parcourt l'arbre de la racine jusqu'à une feuille."""
        if self.prediction is not None:
            return self.prediction
        assert self.feature is not None and self.threshold is not None
        if sample[self.feature] <= self.threshold:
            assert self.left is not None
            return self.left.predict(sample)
        assert self.right is not None
        return self.right.predict(sample)


def bfs_shortest_path(graph: dict[str, list[str]], start: str, goal: str) -> list[str]:
    """Parcours en largeur (BFS) : trouve un plus court chemin en nombre d'arêtes."""
    queue: deque[list[str]] = deque([[start]])
    visited: set[str] = {start}

    while queue:
        path = queue.popleft()
        node = path[-1]
        if node == goal:
            return path
        for neighbor in graph.get(node, []):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(path + [neighbor])
    return []


def dfs_traversal(graph: dict[str, list[str]], start: str) -> list[str]:
    """Parcours en profondeur (DFS itératif avec pile)."""
    stack: list[str] = [start]
    visited: set[str] = set()
    order: list[str] = []

    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            order.append(node)
            # On empile en ordre inverse pour visiter les voisins dans l'ordre naturel
            for neighbor in reversed(graph.get(node, [])):
                if neighbor not in visited:
                    stack.append(neighbor)
    return order


if __name__ == "__main__":
    # 1. Arbre de décision simple pour détecter un e-mail suspect
    tree = DecisionNode(
        feature="num_links",
        threshold=3.0,
        left=DecisionNode(prediction="legitime"),
        right=DecisionNode(
            feature="has_urgent_word",
            threshold=0.5,
            left=DecisionNode(prediction="legitime"),
            right=DecisionNode(prediction="spam"),
        ),
    )

    email_1 = {"num_links": 1.0, "has_urgent_word": 1.0}
    email_2 = {"num_links": 5.0, "has_urgent_word": 1.0}
    print("=== 1. Arbre de décision binaire ===")
    print(f"  Email 1 {email_1} -> {tree.predict(email_1)}")
    print(f"  Email 2 {email_2} -> {tree.predict(email_2)}")

    # 2. Graphe (ex. pipeline de données / graphe de dépendances)
    pipeline_graph: dict[str, list[str]] = {
        "raw_data": ["clean", "audit"],
        "clean": ["features", "split"],
        "audit": ["report"],
        "features": ["train"],
        "split": ["train"],
        "train": ["evaluate"],
        "evaluate": [],
        "report": [],
    }
    print("\n=== 2. Parcours de graphe (liste d'adjacence) ===")
    print(f"  Plus court chemin BFS (raw_data -> evaluate) : {bfs_shortest_path(pipeline_graph, 'raw_data', 'evaluate')}")
    print(f"  Ordre de visite DFS depuis raw_data          : {dfs_traversal(pipeline_graph, 'raw_data')}")
