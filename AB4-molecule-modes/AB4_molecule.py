"""Contains the physical representation of the studied AB4 molecule.
Here we define it by placing 4 atoms in a square shape in xy plane
and 1 atom in z.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

# Choosing random values on purpose to
# test the generality of the approach.
a, b = 1, 1
m_a, m_b = 6.5, 1.0
atoms = np.array(
    [
        np.array([b, 0, 0]),  # Atom 1
        np.array([0, b, 0]),  # Atom 2
        np.array([-b, 0, 0]),  # Atom 3
        np.array([0, -b, 0]),  # Atom 4
        np.array([0, 0, a]),  # Atom 5
    ]
)
atoms_label = {
    "1": atoms[0],
    "2": atoms[1],
    "3": atoms[2],
    "4": atoms[3],
    "5": atoms[4],
}


def build_molecule() -> Axes:
    """Build the molecule figure."""
    ax = plt.figure().add_subplot(projection="3d")

    # xy-plane
    ax.plot([-b, b], [0, 0], [0, 0], "k-")
    ax.plot([0, 0], [-b, b], [0, 0], "k-")

    # xy-z line
    ax.plot([0, 0], [0, 0], [0, a], "k-")

    ax.plot(
        xs=atoms[:-1, 0],
        ys=atoms[:-1, 1],
        zs=atoms[:-1, 2],
        marker="o",
        linestyle="None",
        markersize=8,
        markeredgecolor="#09376e",
        markerfacecolor="#71acf4",
        zorder=99,
    )

    ax.plot(
        xs=atoms[4, 0],
        ys=atoms[4, 1],
        zs=atoms[4, 2],
        marker="o",
        linestyle="None",
        markersize=8,
        markeredgecolor="#267349",
        markerfacecolor="#66cc94",
        zorder=99,
    )

    for label, position in atoms_label.items():
        ax.text(
            position[0] + 0.1,
            position[1] + 0.1,
            position[2],
            label,
            fontsize=12,
            color="black",
            fontweight="bold",
        )

    # Axes limits, ticks & labels
    ax.set_xlim(-b, b)
    ax.set_xticks([-b, 0, b], [r"$-b$", r"$0$", r"$b$"])
    ax.set_ylim(-b, b)
    ax.set_yticks([-b, 0, b], [r"$-b$", r"$0$", r"$b$"])
    ax.set_zlim(0, a)
    ax.set_zticks([0, a], [r"$0$", r"$a$"])

    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_zlabel(r"$z$")

    return ax


if __name__ == "__main__":
    build_molecule()
