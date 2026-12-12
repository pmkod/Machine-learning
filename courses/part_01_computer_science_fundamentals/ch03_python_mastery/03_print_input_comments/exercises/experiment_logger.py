"""Démonstration 3.3 : utiliser print(), input() et des commentaires utiles."""


def main() -> None:
    """Enregistre les paramètres de base d'une expérience ML saisis par l'utilisateur."""
    # Afficher un en-tête lisible grâce à print()
    print("=== Journal d'expérience ML ===")

    # input() renvoie toujours une chaîne de caractères (str),
    # même si l'utilisateur tape un nombre.
    nom_modele = input("Nom du modèle (ex. LogisticRegression) : ")
    nb_epoques_texte = input("Nombre d'époques souhaité : ")

    # Conversion explicite en entier pour pouvoir effectuer un calcul numérique
    nb_epoques = int(nb_epoques_texte)
    secondes_par_epoque = 8  # Hypothèse de référence sur CPU local
    duree_estimee = nb_epoques * secondes_par_epoque

    # Utilisation des paramètres sep et end de print()
    print("\n--- Résumé de la configuration ---")
    print("Modèle", nom_modele, sep=" : ")
    print("Époques", nb_epoques, sep=" : ")
    print("Durée estimée", end=" : ")
    print(duree_estimee, "secondes")


if __name__ == "__main__":
    main()
