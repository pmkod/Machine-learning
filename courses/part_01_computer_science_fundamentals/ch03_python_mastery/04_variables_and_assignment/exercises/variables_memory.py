"""Démonstration 3.4 : variables, affectation, réaffectation et références en mémoire."""

# 1. Constante par convention (MAJUSCULES) et variables d'hyperparamètres (snake_case)
SEED = 42
dataset_size = 1000
batch_size = 50
num_epochs = 10
learning_rate = 0.01

# 2. Réutilisation des variables dans des calculs
steps_per_epoch = dataset_size // batch_size
total_steps = steps_per_epoch * num_epochs

print("=== Configuration initiale ===")
print(f"SEED            = {SEED}")
print(f"steps_per_epoch = {steps_per_epoch}")
print(f"total_steps     = {total_steps}")
print(f"learning_rate   = {learning_rate}")

# 3. Réaffectation : on met à jour une variable existante (ex. decay du learning rate)
learning_rate = learning_rate * 0.5
print(f"\nAprès réduction : learning_rate = {learning_rate}")

# 4. Affectation multiple et échange de deux variables sans variable temporaire
train_ratio, val_ratio = 0.8, 0.2
print(f"\nAvant échange : train_ratio={train_ratio}, val_ratio={val_ratio}")
train_ratio, val_ratio = val_ratio, train_ratio
print(f"Après échange : train_ratio={train_ratio}, val_ratio={val_ratio}")

# 5. Modèle de référence en mémoire : deux noms peuvent pointer vers le même objet
best_score = 0.91
current_score = best_score
print("\n=== Références en mémoire ===")
print(f"Même objet au départ ? {id(best_score) == id(current_score)}")

# Réaffecter current_score crée une nouvelle liaison sans modifier best_score
current_score = 0.94
print(f"best_score    = {best_score}")
print(f"current_score = {current_score}")
print(f"Même objet après réaffectation ? {id(best_score) == id(current_score)}")
