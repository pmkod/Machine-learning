"""Exemples pratiques : pile (LIFO), file (FIFO) et table de hachage (dict/set).

Illustre les usages classiques et des applications directes en ingénierie ML :
- Pile : vérification de parenthèses équilibrées.
- File : file de traitement de mini-lots (batches) avec collections.deque.
- Table de hachage : encodage d'un vocabulaire (token -> identifiant entier) en O(1).
"""

from collections import deque


def is_balanced_parentheses(expression: str) -> bool:
    """Utilise une pile (LIFO) pour vérifier l'équilibre des parenthèses/crochets."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []

    for char in expression:
        if char in pairs.values():
            stack.append(char)  # push en O(1) amorti
        elif char in pairs:
            if not stack or stack.pop() != pairs[char]:  # pop en O(1)
                return False
    return len(stack) == 0


def process_inference_queue(requests: list[str]) -> list[str]:
    """Traite des requêtes d'inférence dans l'ordre d'arrivée (FIFO) avec deque."""
    queue: deque[str] = deque(requests)
    processed: list[str] = []
    while queue:
        req = queue.popleft()  # O(1), contrairement à list.pop(0) qui est O(n)
        processed.append(f"traité:{req}")
    return processed


def build_vocab_index(tokens: list[str]) -> dict[str, int]:
    """Construit une table de hachage token -> id entier (comme un tokenizer NLP)."""
    vocab: dict[str, int] = {}
    for token in tokens:
        if token not in vocab:  # recherche O(1) en moyenne
            vocab[token] = len(vocab)
    return vocab


if __name__ == "__main__":
    print("=== 1. Pile (LIFO) : vérification de parenthèses ===")
    for expr in ("(a + [b * c])", "([)]", "((x + 1)"):
        print(f"  {expr:15s} -> équilibrée : {is_balanced_parentheses(expr)}")

    print("\n=== 2. File (FIFO) : requêtes d'inférence ===")
    reqs = ["img_01", "img_02", "img_03"]
    print(f"  Ordre traité : {process_inference_queue(reqs)}")

    print("\n=== 3. Table de hachage (dict) : vocabulaire NLP ===")
    corpus = ["le", "modèle", "apprend", "sur", "le", "modèle", "de", "données"]
    vocab = build_vocab_index(corpus)
    encoded = [vocab[token] for token in corpus]
    print(f"  Vocabulaire : {vocab}")
    print(f"  Texte encodé : {encoded}")
