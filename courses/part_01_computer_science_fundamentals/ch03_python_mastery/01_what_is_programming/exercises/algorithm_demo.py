"""Démonstration 3.1 : d'un algorithme simple à un programme Python exécuté par l'interpréteur."""

import platform

# Étape 1 : Définir les entrées (scores de précision de 4 expériences en %)
scores = [78.5, 82.0, 84.5, 81.0]
seuil_minimal = 80.0

# Étape 2 : Calculer la moyenne (algorithme : somme divisée par le nombre d'éléments)
total = 0.0
nombre_experiences = 0

for score in scores:
    total = total + score
    nombre_experiences = nombre_experiences + 1

moyenne = total / nombre_experiences

# Étape 3 : Prendre une décision à partir du résultat
est_valide = moyenne >= seuil_minimal

# Étape 4 : Afficher les résultats et des informations sur l'interpréteur
print(f"Interpréteur utilisé : {platform.python_implementation()} {platform.python_version()}")
print(f"Scores mesurés       : {scores}")
print(f"Moyenne calculée     : {moyenne:.2f} %")
print(f"Seuil minimal        : {seuil_minimal:.2f} %")
print(f"Modèle retenu ?      : {est_valide}")
