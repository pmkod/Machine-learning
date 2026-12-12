"""Simulation d'un service d'inférence robuste tel que conçu par un ingénieur ML."""

import time
from typing import Any

MODEL_VERSION = "credit_score_v1.0"


def raw_model_predict(income_k: float, debt_ratio: float) -> float:
    """Modèle linéaire simplifié qui renvoie un score de risque entre 0 et 1."""
    raw_score = 0.25 + 0.85 * debt_ratio - 0.004 * income_k
    return max(0.0, min(1.0, raw_score))


def serve_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    """Valide les entrées, exécute le modèle et journalise les métadonnées d'inférence."""
    start = time.perf_counter()

    # 1. Validation des données d'entrée (contrat de schéma)
    for field in ("income_k", "debt_ratio"):
        if field not in payload:
            return {"status": "error", "reason": f"Champ manquant : {field}", "model_version": MODEL_VERSION}
        if not isinstance(payload[field], (int, float)):
            return {"status": "error", "reason": f"Type invalide pour : {field}", "model_version": MODEL_VERSION}

    income_k = float(payload["income_k"])
    debt_ratio = float(payload["debt_ratio"])

    if income_k <= 0 or not (0.0 <= debt_ratio <= 1.0):
        return {"status": "error", "reason": "Valeurs hors plage métier", "model_version": MODEL_VERSION}

    # 2. Inférence
    risk_score = raw_model_predict(income_k, debt_ratio)
    decision = "REFUS" if risk_score >= 0.6 else "ACCEPTATION"
    latency_ms = (time.perf_counter() - start) * 1000

    # 3. Réponse structurée pour le suivi en production
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "risk_score": round(risk_score, 3),
        "decision": decision,
        "latency_ms": round(latency_ms, 4),
    }


if __name__ == "__main__":
    requests = [
        {"income_k": 55, "debt_ratio": 0.25},
        {"income_k": 28, "debt_ratio": 0.70},
        {"income_k": -10, "debt_ratio": 0.30},
        {"income_k": 45},
    ]

    for idx, req in enumerate(requests, start=1):
        res = serve_prediction(req)
        # On masque la latence exacte (dépendante de la machine) dans le résumé comparatif
        summary = {k: v for k, v in res.items() if k != "latency_ms"}
        print(f"Requête #{idx} {req} -> {summary}")
