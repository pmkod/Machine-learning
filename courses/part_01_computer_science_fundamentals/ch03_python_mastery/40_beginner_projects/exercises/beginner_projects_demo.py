"""Démonstration des 3 mini-projets débutants (point 3.40).

Chaque mini-projet sépare la logique métier (fonctions/classes testables)
de l'interface utilisateur console, afin de faciliter les tests et l'évolution.
"""

from __future__ import annotations

from dataclasses import dataclass


# --- Mini-projet 1 : Calculatrice interactive ---


def calculate(left: float, operator: str, right: float) -> float:
    """Évalue une opération arithmétique de base (+, -, *, /)."""
    if operator == "+":
        return left + right
    if operator == "-":
        return left - right
    if operator == "*":
        return left * right
    if operator == "/":
        if right == 0:
            raise ZeroDivisionError("Division par zéro impossible.")
        return left / right
    raise ValueError(f"Opérateur non supporté : {operator!r}")


# --- Mini-projet 2 : Jeu du nombre mystère ---


def evaluate_guess(secret: int, guess: int) -> str:
    """Compare une proposition au nombre secret."""
    if guess < secret:
        return "PLUS_GRAND"
    if guess > secret:
        return "PLUS_PETIT"
    return "TROUVE"


def simulate_mystery_game(secret: int, low: int = 1, high: int = 100) -> list[tuple[int, str]]:
    """Simule une partie en utilisant une stratégie de recherche dichotomique."""
    history: list[tuple[int, str]] = []
    while low <= high:
        guess = (low + high) // 2
        verdict = evaluate_guess(secret, guess)
        history.append((guess, verdict))
        if verdict == "TROUVE":
            break
        if verdict == "PLUS_GRAND":
            low = guess + 1
        else:
            high = guess - 1
    return history


# --- Mini-projet 3 : Gestionnaire de tâches en console ---


@dataclass
class Task:
    """Représente une tâche à accomplir."""

    task_id: int
    title: str
    done: bool = False


class TaskManager:
    """Gère une liste de tâches en mémoire."""

    def __init__(self) -> None:
        self._tasks: list[Task] = []
        self._next_id: int = 1

    def add_task(self, title: str) -> Task:
        cleaned = title.strip()
        if not cleaned:
            raise ValueError("Le titre d'une tâche ne peut pas être vide.")
        task = Task(task_id=self._next_id, title=cleaned)
        self._tasks.append(task)
        self._next_id += 1
        return task

    def complete_task(self, task_id: int) -> None:
        for task in self._tasks:
            if task.task_id == task_id:
                task.done = True
                return
        raise KeyError(f"Tâche introuvable : id={task_id}")

    def list_tasks(self, only_pending: bool = False) -> list[Task]:
        if only_pending:
            return [t for t in self._tasks if not t.done]
        return list(self._tasks)


def main() -> None:
    print("=== 1. Calculatrice ===")
    for expr in [(12, "+", 8), (15, "/", 4), (9, "/", 0)]:
        a, op, b = expr
        try:
            res = calculate(a, op, b)
            print(f"{a} {op} {b} = {res}")
        except (ZeroDivisionError, ValueError) as exc:
            print(f"{a} {op} {b} -> Erreur : {exc}")

    print("\n=== 2. Jeu du nombre mystère (secret = 73) ===")
    attempts = simulate_mystery_game(secret=73)
    for step, (guess, verdict) in enumerate(attempts, start=1):
        print(f"Essai {step} : {guess:3d} -> {verdict}")

    print("\n=== 3. Gestionnaire de tâches ===")
    manager = TaskManager()
    manager.add_task("Réviser les listes et dictionnaires")
    manager.add_task("Écrire les tests unitaires")
    manager.add_task("Nettoyer le script CSV")
    manager.complete_task(1)

    for task in manager.list_tasks():
        status = "x" if task.done else " "
        print(f"[{status}] #{task.task_id} {task.title}")
    print(f"Tâches restantes : {len(manager.list_tasks(only_pending=True))}")


if __name__ == "__main__":
    main()
