"""Démonstration de la méthodologie de résolution de problèmes algorithmiques.

Compare systématiquement une solution force brute (O(n*k) ou O(n^2))
à une solution optimisée (O(n)) utilisant deux patterns clés :
1. Fenêtre glissante (Sliding Window) : pic de latence moyen sur une série temporelle.
2. Table de hachage (Hash Map) : détection de paires atteignant une cible (Two Sum).
"""


def max_window_average_brute(values: list[float], k: int) -> float:
    """Force brute : O(n * k). Recalcule chaque somme de fenêtre de zéro."""
    if k <= 0 or k > len(values):
        raise ValueError("k doit être compris entre 1 et len(values).")
    best_sum = float("-inf")
    for start in range(len(values) - k + 1):
        window_sum = sum(values[start : start + k])
        if window_sum > best_sum:
            best_sum = window_sum
    return best_sum / k


def max_window_average_sliding(values: list[float], k: int) -> float:
    """Fenêtre glissante : O(n). Met à jour la somme en O(1) à chaque pas."""
    if k <= 0 or k > len(values):
        raise ValueError("k doit être compris entre 1 et len(values).")
    window_sum = sum(values[:k])
    best_sum = window_sum
    for i in range(k, len(values)):
        window_sum += values[i] - values[i - k]
        if window_sum > best_sum:
            best_sum = window_sum
    return best_sum / k


def two_sum_brute(nums: list[int], target: int) -> tuple[int, int] | None:
    """Force brute : O(n^2) temps, O(1) mémoire."""
    n = len(nums)
    for i in range(n):
        for j in range(i + 1, n):
            if nums[i] + nums[j] == target:
                return (i, j)
    return None


def two_sum_hash(nums: list[int], target: int) -> tuple[int, int] | None:
    """Table de hachage : O(n) temps moyen, O(n) mémoire."""
    seen: dict[int, int] = {}
    for index, value in enumerate(nums):
        complement = target - value
        if complement in seen:
            return (seen[complement], index)
        seen[value] = index
    return None


if __name__ == "__main__":
    # 1. Fenêtre glissante sur des latences d'inférence (en ms)
    latencies_ms = [12.0, 15.0, 48.0, 52.0, 45.0, 18.0, 14.0, 20.0]
    k = 3
    brute_avg = max_window_average_brute(latencies_ms, k)
    sliding_avg = max_window_average_sliding(latencies_ms, k)
    assert abs(brute_avg - sliding_avg) < 1e-9

    print("=== Pattern 1 : Fenêtre glissante (Sliding Window) ===")
    print(f"Latences (ms) : {latencies_ms}")
    print(f"Pic moyen sur fenêtre k={k} (force brute) : {brute_avg:.2f} ms")
    print(f"Pic moyen sur fenêtre k={k} (optimisé)    : {sliding_avg:.2f} ms")

    # 2. Table de hachage (Two Sum) + vérification sur cas limites
    weights = [14, 7, 23, 9, 11, 30]
    target = 20
    res_brute = two_sum_brute(weights, target)
    res_hash = two_sum_hash(weights, target)
    assert res_brute == res_hash

    print("\n=== Pattern 2 : Table de hachage (Two Sum) ===")
    print(f"Poids : {weights}, cible = {target}")
    print(f"Force brute O(n^2) : indices = {res_brute}")
    print(f"Hash map    O(n)   : indices = {res_hash}")

    # Vérification des cas limites (liste vide, 1 élément, pas de solution)
    assert two_sum_hash([], 10) is None
    assert two_sum_hash([10], 10) is None
    assert two_sum_hash([1, 2, 3], 99) is None
    print("Tests des cas limites : OK")
