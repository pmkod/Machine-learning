"""Démonstration du fonctionnement bas niveau : binaire, mémoire et cycle CPU.

Utilise uniquement la bibliothèque standard Python 3.
"""

from array import array
import struct
import sys


def demo_binary_representation() -> None:
    """Illustre comment entiers, texte et flottants sont stockés en bits."""
    number = 42
    char = "A"
    pi_approx = 3.14

    # Représentation binaire d'un entier et d'un caractère ASCII/UTF-8
    print("=== 1. Représentation binaire ===")
    print(f"Entier {number} en binaire (8 bits) : {number:08b}")
    print(f"Caractère '{char}' -> code ASCII {ord(char)} -> binaire : {ord(char):08b}")

    # Flottant simple précision (float32, 4 octets = 32 bits, norme IEEE 754)
    packed_f32 = struct.pack(">f", pi_approx)
    bits_f32 = "".join(f"{byte:08b}" for byte in packed_f32)
    unpacked_f32 = struct.unpack(">f", packed_f32)[0]
    print(f"Flottant {pi_approx} en float32 (32 bits) : {bits_f32}")
    print(f"Valeur relue depuis float32           : {unpacked_f32:.10f}")


def demo_memory_footprint(n_elements: int = 100_000) -> None:
    """Compare l'empreinte mémoire entre list Python, float64 et float32."""
    py_list = [float(i) for i in range(n_elements)]
    arr_f64 = array("d", py_list)  # double précision : 8 octets / élément
    arr_f32 = array("f", py_list)  # simple précision : 4 octets / élément

    # Pour une liste Python, sys.getsizeof(py_list) ne compte que les pointeurs ;
    # il faut ajouter la taille de chaque objet float référencé.
    list_total_bytes = sys.getsizeof(py_list) + sum(sys.getsizeof(x) for x in py_list)
    arr_f64_bytes = sys.getsizeof(arr_f64)
    arr_f32_bytes = sys.getsizeof(arr_f32)

    print(f"\n=== 2. Empreinte mémoire pour {n_elements:,} nombres ===")
    print(f"list[float] Python (objets + pointeurs) : {list_total_bytes / 1024:8.1f} Kio")
    print(f"array('d') contigu (float64, 8 o/val)   : {arr_f64_bytes / 1024:8.1f} Kio")
    print(f"array('f') contigu (float32, 4 o/val)   : {arr_f32_bytes / 1024:8.1f} Kio")
    print(f"Facteur de réduction (list -> float32)  : x{list_total_bytes / arr_f32_bytes:.1f}")


def run_mini_cpu(program: list[tuple[str, int]]) -> int:
    """Simule le cycle Fetch-Decode-Execute d'un CPU minimal à 1 registre."""
    accumulator = 0  # Registre de calcul (équivalent simplifié dans le CPU)
    pc = 0  # Program Counter : adresse de la prochaine instruction

    print("\n=== 3. Simulation du cycle CPU (Fetch-Decode-Execute) ===")
    while pc < len(program):
        # 1. FETCH : lire l'instruction pointée par le Program Counter
        opcode, operand = program[pc]
        pc += 1

        # 2. DECODE & 3. EXECUTE : interpréter et exécuter dans l'UAL
        if opcode == "LOAD":
            accumulator = operand
        elif opcode == "ADD":
            accumulator += operand
        elif opcode == "MUL":
            accumulator *= operand
        elif opcode == "HALT":
            print(f"  PC={pc - 1} | HALT           -> Fin du programme (ACC={accumulator})")
            break
        else:
            raise ValueError(f"Instruction inconnue : {opcode}")

        print(f"  PC={pc - 1} | {opcode:4s} {operand:<9d} -> ACC={accumulator}")

    return accumulator


if __name__ == "__main__":
    demo_binary_representation()
    demo_memory_footprint(100_000)
    # Calcul de (10 + 5) * 3
    sample_program = [
        ("LOAD", 10),
        ("ADD", 5),
        ("MUL", 3),
        ("HALT", 0),
    ]
    result = run_mini_cpu(sample_program)
    print(f"Résultat final dans le registre ACC : {result}")
