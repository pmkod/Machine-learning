"""Démonstration 3.2 : premier script Python reproductible."""

import sys

# Informations sur l'environnement d'exécution
python_version = sys.version.split()[0]

print("Bonjour depuis mon premier script Python !")
print(f"Version de Python exécutée : {python_version}")

# Petit calcul concret : estimation du temps d'entraînement d'un modèle
nombre_epoques = 5
secondes_par_epoque = 12
temps_total_secondes = nombre_epoques * secondes_par_epoque

print(
    f"Temps estimé pour {nombre_epoques} époques "
    f"({secondes_par_epoque} s/époque) : {temps_total_secondes} secondes."
)
