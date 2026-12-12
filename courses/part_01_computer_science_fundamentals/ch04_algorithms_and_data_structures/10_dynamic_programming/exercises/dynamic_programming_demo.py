"""Démonstration de la programmation dynamique (mémoïsation & tabulation).

1. Fibonacci : comparaison naïf vs top-down (@lru_cache) vs bottom-up O(1) espace.
2. Distance d'édition (Levenshtein) pour le NLP / correction orthographique.
3. Sac à dos 0/1 appliqué à la sélection de features ML sous budget de latence.
"""

from functools import lru_cache


def fib_memoized(n: int) -> tuple[int, int]:
    """Top-down avec mémoïsation : retourne (valeur, nb_appels_réels)."""
    real_calls = 0

    @lru_cache(maxsize=None)
    def solve(k: int) -> int:
        nonlocal real_calls
        real_calls += 1
        if k <= 1:
            return k
        return solve(k - 1) + solve(k - 2)

    return solve(n), real_calls


def fib_bottom_up(n: int) -> int:
    """Bottom-up (tabulation optimisée en O(1) mémoire)."""
    if n <= 1:
        return n
    prev2, prev1 = 0, 1
    for _ in range(2, n + 1):
        prev2, prev1 = prev1, prev2 + prev1
    return prev1


def levenshtein_distance(source: str, target: str) -> int:
    """Calcule la distance d'édition minimale (insertion, suppression, substitution)."""
    m, n = len(source), len(target)
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if source[i - 1] == target[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,        # suppression
                dp[i][j - 1] + 1,        # insertion
                dp[i - 1][j - 1] + cost, # substitution (ou identique si cost == 0)
            )
    return dp[m][n]


def select_features_knapsack(
    features: list[tuple[str, int, int]],
    latency_budget_ms: int,
) -> tuple[int, list[str]]:
    """Sac à dos 0/1 : maximise le gain de score sous une contrainte de latence (ms).

    Chaque feature est un tuple (nom, latence_ms, gain_score).
    """
    n = len(features)
    dp = [[0] * (latency_budget_ms + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        _, cost, gain = features[i - 1]
        for b in range(latency_budget_ms + 1):
            dp[i][b] = dp[i - 1][b]  # ne pas prendre la feature i
            if cost <= b:
                dp[i][b] = max(dp[i][b], dp[i - 1][b - cost] + gain)

    # Reconstruction des features sélectionnées
    selected: list[str] = []
    b = latency_budget_ms
    for i in range(n, 0, -1):
        if dp[i][b] != dp[i - 1][b]:
            name, cost, _ = features[i - 1]
            selected.append(name)
            b -= cost
    selected.reverse()

    return dp[n][latency_budget_ms], selected


if __name__ == "__main__":
    # 1. Fibonacci avec mémoïsation et bottom-up
    val_memo, calls_memo = fib_memoized(30)
    val_bu = fib_bottom_up(30)
    print("=== Fibonacci(30) ===")
    print(f"Top-down (lru_cache) : valeur={val_memo}, calculs uniques={calls_memo}")
    print(f"Bottom-up (O(1) mem) : valeur={val_bu}")

    # 2. Distance de Levenshtein (NLP)
    pairs = [("chat", "chats"), ("machine", "machin"), ("algorithme", "logarithme")]
    print("\n=== Distance de Levenshtein ===")
    for a, b in pairs:
        print(f"  '{a}' -> '{b}' : distance = {levenshtein_distance(a, b)}")

    # 3. Sélection de features sous contrainte de latence (Sac à dos 0/1)
    candidate_features = [
        ("user_age", 2, 10),
        ("rolling_7d_clicks", 5, 28),
        ("text_embedding", 8, 42),
        ("geo_distance", 3, 18),
        ("session_duration", 4, 21),
    ]
    budget = 10
    best_gain, chosen = select_features_knapsack(candidate_features, latency_budget_ms=budget)
    print(f"\n=== Sélection de features (budget = {budget} ms) ===")
    print(f"Gain maximal : {best_gain} points")
    print(f"Features retenues : {chosen}")
