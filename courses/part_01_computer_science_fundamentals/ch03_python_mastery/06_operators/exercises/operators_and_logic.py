"""Démonstration des opérateurs arithmétiques, de comparaison et logiques en Python.

Illustre : /, //, %, **, priorité des opérateurs, comparaisons chaînées,
and/or/not, évaluation paresseuse (short-circuit) et filtrage de prédictions ML.
"""


def compute_batch_layout(n_samples: int, batch_size: int) -> tuple[int, int]:
    """Calcule le nombre de lots complets et le reste d'exemples."""
    full_batches = n_samples // batch_size
    remainder = n_samples % batch_size
    return full_batches, remainder


def safe_accuracy(correct: int, total: int) -> float:
    """Calcule une précision sans division par zéro grâce au court-circuit logique."""
    # Si total == 0, la division n'est jamais évaluée.
    if total > 0 and correct >= 0:
        return correct / total
    return 0.0


def should_auto_accept(
    confidence: float | None,
    latency_ms: float,
    is_blocked: bool,
    min_confidence: float = 0.85,
    max_latency_ms: float = 200.0,
) -> bool:
    """Décide si une prédiction ML peut être acceptée automatiquement."""
    # Court-circuit : si confidence is None, les comparaisons numériques ne s'exécutent pas.
    valid_confidence = (
        confidence is not None and min_confidence <= confidence <= 1.0
    )
    within_sla = 0.0 < latency_ms <= max_latency_ms
    return valid_confidence and within_sla and not is_blocked


if __name__ == "__main__":
    print("=== 1. Opérateurs arithmétiques ===")
    full, rem = compute_batch_layout(n_samples=100, batch_size=32)
    print(f"100 / 32  = {100 / 32:.4f} (division flottante)")
    print(f"100 // 32 = {full} (lots complets)")
    print(f"100 % 32  = {rem} (exemples restants)")
    print(f"2 ** 8    = {2 ** 8} (puissance)")
    print(f"Priorité  : 2 + 3 * 4 = {2 + 3 * 4}, (2 + 3) * 4 = {(2 + 3) * 4}")

    print("\n=== 2. Comparaisons chaînées et court-circuit ===")
    score = 0.91
    print(f"0.0 <= {score} <= 1.0 -> {0.0 <= score <= 1.0}")
    print(f"safe_accuracy(85, 100) -> {safe_accuracy(85, 100):.2f}")
    print(f"safe_accuracy(0, 0)    -> {safe_accuracy(0, 0):.2f} (pas de ZeroDivisionError)")

    print("\n=== 3. Règle de décision ML (and / or / not) ===")
    cases = [
        ("Cas nominal", 0.92, 45.0, False),
        ("Confiance trop basse", 0.70, 45.0, False),
        ("Latence hors budget", 0.95, 250.0, False),
        ("Utilisateur bloqué", 0.99, 30.0, True),
        ("Score manquant (None)", None, 30.0, False),
    ]
    for label, conf, lat, blocked in cases:
        decision = should_auto_accept(conf, lat, blocked)
        print(f"{label:<23} | conf={str(conf):<4} | lat={lat:5.1f} ms -> accepté={decision}")
