"""Boucle while avec critère de convergence et garde-fou d'itérations maximales."""


def minimize_quadratic(
    start_x: float,
    learning_rate: float = 0.2,
    tolerance: float = 1e-4,
    max_steps: int = 50,
) -> tuple[float, int, bool]:
    """Minimise f(x) = (x - 3)^2 par descente de gradient simple.

    Retourne (x_final, nombre_etapes, a_converge).
    """
    x = start_x
    step = 0
    converged = False

    while step < max_steps and not converged:
        # Dérivée de f(x) = (x - 3)^2 -> f'(x) = 2 * (x - 3)
        gradient = 2.0 * (x - 3.0)
        new_x = x - learning_rate * gradient
        delta = abs(new_x - x)

        x = new_x
        step += 1

        if delta < tolerance:
            converged = True

    return x, step, converged


if __name__ == "__main__":
    for lr in (0.2, 0.02):
        final_x, steps, ok = minimize_quadratic(start_x=10.0, learning_rate=lr, max_steps=30)
        status = "convergé" if ok else "arrêté (max_steps atteint)"
        print(f"lr={lr:<4} -> x={final_x:.5f}, étapes={steps:2d}, statut={status}")
