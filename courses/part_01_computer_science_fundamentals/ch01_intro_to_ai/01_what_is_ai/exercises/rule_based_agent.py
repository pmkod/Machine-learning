"""Exemple minimal d'un agent IA simple basé sur des règles (IA symbolique).

Illustre le concept d'agent rationnel (percevoir -> décider -> agir)
sans apprentissage automatique : les règles sont entièrement codées à la main.
"""

from typing import Literal

Action = Literal["CHAUFFER", "REFROIDIR", "NE_RIEN_FAIRE"]


def thermostat_agent(temperature_c: float, target_c: float = 21.0, tolerance_c: float = 0.5) -> Action:
    """Décide de l'action à effectuer à partir de la température perçue.

    Args:
        temperature_c: Température mesurée en degrés Celsius.
        target_c: Température cible souhaitée.
        tolerance_c: Marge d'hystérésis pour éviter les oscillations rapides.

    Returns:
        L'action choisie par l'agent.
    """
    if temperature_c < target_c - tolerance_c:
        return "CHAUFFER"
    if temperature_c > target_c + tolerance_c:
        return "REFROIDIR"
    return "NE_RIEN_FAIRE"


if __name__ == "__main__":
    mesures = [18.5, 20.8, 21.2, 23.0]
    for temp in mesures:
        action = thermostat_agent(temp)
        print(f"Température mesurée : {temp:4.1f} °C -> Action : {action}")
