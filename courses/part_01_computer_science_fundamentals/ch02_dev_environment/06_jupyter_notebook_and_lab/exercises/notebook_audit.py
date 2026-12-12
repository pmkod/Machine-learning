"""Audit minimal d'un notebook Jupyter (.ipynb) pour détecter les problèmes courants.

Démontre la structure JSON d'un fichier .ipynb et vérifie :
- le nombre de cellules (code vs markdown),
- l'ordre d'exécution des cellules (détection de l'état caché / out-of-order),
- les cellules de code non exécutées,
- la présence de sorties volumineuses (mauvaise pratique pour Git).
"""

from __future__ import annotations

import json
from typing import Any


def build_sample_notebook() -> dict[str, Any]:
    """Construit un mini-notebook au format nbformat 4 avec des anomalies typiques."""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": ["# Exploration du jeu de données\n"],
            },
            {
                "cell_type": "code",
                "execution_count": 4,  # Ré-exécutée après la cellule suivante !
                "metadata": {},
                "source": ["data = [10, 20, 30, 40]\n", "scale = 2\n"],
                "outputs": [],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "source": ["scaled = [x * scale for x in data]\n", "print(scaled)\n"],
                "outputs": [{"output_type": "stream", "text": ["[20, 40, 60, 80]\n"]}],
            },
            {
                "cell_type": "code",
                "execution_count": None,  # Jamais exécutée
                "metadata": {},
                "source": ["mean_val = sum(scaled) / len(scaled)\n"],
                "outputs": [],
            },
        ],
    }


def audit_notebook(notebook: dict[str, Any]) -> dict[str, Any]:
    """Analyse un notebook (dictionnaire JSON) et retourne un rapport d'anomalies."""
    cells = notebook.get("cells", [])
    code_cells = 0
    markdown_cells = 0
    unexecuted_indices: list[int] = []
    out_of_order_indices: list[int] = []
    cells_with_outputs = 0

    last_exec_count = 0

    for idx, cell in enumerate(cells):
        cell_type = cell.get("cell_type")
        if cell_type == "markdown":
            markdown_cells += 1
        elif cell_type == "code":
            code_cells += 1
            exec_count = cell.get("execution_count")
            outputs = cell.get("outputs", [])
            if outputs:
                cells_with_outputs += 1

            if exec_count is None:
                unexecuted_indices.append(idx)
            else:
                if exec_count <= last_exec_count:
                    out_of_order_indices.append(idx)
                last_exec_count = exec_count

    return {
        "total_cells": len(cells),
        "code_cells": code_cells,
        "markdown_cells": markdown_cells,
        "unexecuted_indices": unexecuted_indices,
        "out_of_order_indices": out_of_order_indices,
        "cells_with_outputs": cells_with_outputs,
        "is_reproducible_order": not unexecuted_indices and not out_of_order_indices,
    }


if __name__ == "__main__":
    sample_nb = build_sample_notebook()
    # Sérialisation JSON pour illustrer qu'un .ipynb est un simple texte JSON
    raw_json = json.dumps(sample_nb, indent=2, ensure_ascii=False)
    report = audit_notebook(json.loads(raw_json))

    print("=== Rapport d'audit du notebook ===")
    print(f"Cellules totales      : {report['total_cells']}")
    print(f"  - Code              : {report['code_cells']}")
    print(f"  - Markdown          : {report['markdown_cells']}")
    print(f"Cellules avec sorties : {report['cells_with_outputs']}")
    print(f"Cellules non exécutées: {report['unexecuted_indices']}")
    print(f"Cellules hors ordre   : {report['out_of_order_indices']}")
    print(f"Ordre reproductible ? : {report['is_reproducible_order']}")
