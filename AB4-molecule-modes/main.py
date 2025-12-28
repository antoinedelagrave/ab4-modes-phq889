"""C4v point group working script."""

import matplotlib.pyplot as plt
import numpy as np
from ab4_molecule import a, atoms, atoms_label, b, build_molecule, m_a, m_b
from rich import print

np.set_printoptions(precision=2, suppress=True)

# -------------------
# General information
# -------------------
# C4v vectorial representation of the 8 symmetry operations
C4v_operations = {
    "E": np.eye(3),
    "C2": np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]),
    "C4+": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    "C4-": np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
    "sigma_v": np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]]),
    "sigma_h": np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    "sigma_d1": np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]]),
    "sigma_d2": np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]),
}
C4v_order = len(C4v_operations)

# Character tables
# Classes: E, C2, 2(C4), 2(sigma v & h), 2(sigma d1 & d2)
C4v_table_extended = {
    "A1": np.array([1, 1, 1, 1, 1, 1, 1, 1]),
    "A2": np.array([1, 1, 1, 1, -1, -1, -1, -1]),
    "B1": np.array([1, 1, -1, -1, 1, 1, -1, -1]),
    "B2": np.array([1, 1, -1, -1, -1, -1, 1, 1]),
    "E": np.array([2, -2, 0, 0, 0, 0, 0, 0]),
}


def representation_multiplicity(table: dict, repr_characters: np.ndarray) -> np.ndarray:
    """Applies the characters orthogonality relation to compute the
    multiplicity of the irreps. within a given representation.
    """
    comps = np.zeros(len(table))

    for idx, (name, irrep) in enumerate(table.items()):
        mj = 1 / C4v_order * np.sum(irrep * repr_characters.conj())
        comps[idx] = mj
        print(f"{name}: {mj:.1f}")

    return comps


def compute_representations() -> None:
    """Computes and show the different representations for
    C4v, i.e., vectorial, axial, mechanical and vibrational.
    """
    # ---------------
    # Vectorial repr.
    # Matrix representations for each conjugacy class
    print("Vectorial repr.:")
    vectorial_characters = np.array(
        [np.trace(repr) for repr in C4v_operations.values()]
    )
    vectorial_irrep_components = representation_multiplicity(
        C4v_table_extended, vectorial_characters
    )

    # ----------------
    # Rotational repr.
    # ----------------
    print("\nRotational repr.:")
    # For rotations, proper rotations keep sign, improper operations (reflections) change sign
    det_sign = np.array([1, 1, 1, 1, -1, -1, -1, -1])  # Det of each operation
    R_families = np.array(
        [v_repr * det_sign[idx] for idx, v_repr in enumerate(C4v_operations.values())]
    )
    rotational_characters = np.array([np.trace(repr) for repr in R_families])
    rotational_irrep_components = representation_multiplicity(
        C4v_table_extended, rotational_characters
    )

    # ----------------
    # Mechanical repr.
    # ----------------
    print("\nMechanical repr.:")
    # Number of atoms that remain unmoved under each symmetry operation
    invariant_atoms = np.array([5, 1, 1, 1, 3, 3, 1, 1])
    mechanical_characters = vectorial_characters * invariant_atoms
    mechanical_irrep_components = representation_multiplicity(
        C4v_table_extended, mechanical_characters
    )

    # -----------------
    # Vibrational repr.
    # -----------------
    vibrational_irrep_components = (
        mechanical_irrep_components
        - vectorial_irrep_components
        - rotational_irrep_components
    )

    print("\nVibrational modes decomposition:")
    for idx, (name, _) in enumerate(C4v_table_extended.items()):
        if vibrational_irrep_components[idx] > 0:
            print(f"{name}: {vibrational_irrep_components[idx]:.0f}")
    print("\n")

    return


def build_mechanical_repr(operation: np.ndarray) -> np.ndarray:
    """Builds the mechanical representation matrix for a
    given element."""
    T = np.zeros(shape=(5, 5))
    for i, atom in enumerate(atoms):
        new_atom = operation @ atom
        for name, pos in atoms_label.items():
            if np.allclose(new_atom, pos):
                T[int(name) - 1, i] = 1
                break

    return np.kron(T, operation)


def salcs_to_coordinates(salcs: np.ndarray, print_coords: bool = False) -> np.ndarray:
    """Returns the coordinates of the atoms according to salcs output
    after displacement.
    """
    coords_array = np.zeros(shape=(5, 3))
    for idx, (name, _) in enumerate(atoms_label.items()):
        atom_idx_coords = salcs[idx * 3 : (idx * 3) + 3]
        coords_array[idx] = atom_idx_coords

    if print_coords:
        print(coords_array)

    return coords_array


def project_onto_irrep(basis_vector: np.ndarray, irrep_name: str) -> np.ndarray:
    """Applies the projector method to given displacements according
    to one of the irreps.

    (Note: basis vector should be coherent w/ mechanical repr. thus 15x1
    dimension is required for the expression of the displacement.)
    """
    salc = np.zeros(15)
    for i, (_, op_matrix) in enumerate(C4v_operations.items()):
        M = build_mechanical_repr(op_matrix)
        character = C4v_table_extended[irrep_name][i]
        salc += character * (M @ basis_vector)

    salcs = salcs_to_coordinates(salc / C4v_order)

    # Normalize the coords.
    for idx, vec in enumerate(salcs):
        if not np.allclose(vec, np.zeros(3)):
            norm = np.linalg.norm(vec)
            salcs[idx] = vec / norm
        else:
            continue

    return salcs


def plot_salc_on_molecule(
    salc: np.ndarray, irrep: str, save: str = "", type: str = "salcs"
) -> None:
    """Plots the salc as arrows place on the atoms of the AB4 molecule
    generated by given displacement.
    """
    ax = build_molecule()

    if type == "salcs":
        color, path = "#cd5c5c", "./ab4-molecule-modes/coordinates"
    elif type == "modes":
        color, path = "#DDA0DD", "./ab4-molecule-modes/modes"
    else:
        print(f"Type of plot: {type} is invalid.")
        exit(0)

    for idx, atom in enumerate(salc):
        ax.quiver(
            atoms[idx][0],
            atoms[idx][1],
            atoms[idx][2],
            atom[0],
            atom[1],
            atom[2],
            color=color,
            arrow_length_ratio=0.25,
            linewidths=1,
            normalize=True,
            length=0.25,
        )

    if type == "modes":
        ax.plot(
            [0],
            [0],
            [a * m_a / (4 * m_b + m_a)],
            marker="H",
            linestyle="None",
            markersize=8,
            markeredgecolor="#b1871b",
            markerfacecolor="#f2dca6",
        )
        ax.text(0.1, 0.1, a * m_a / (4 * m_b + m_a), "Center of mass")

    if save:
        plt.savefig(f"./{path}/{irrep}/{save}.pdf", bbox_inches="tight")
        return

    plt.show()


def compute_center_of_mass(
    salc: np.ndarray = None, mass_b: float = m_b, mass_a: float = m_a, name: str = ""
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the center of mass of the molecule according to given normalized
    displacement(s) applied on the equilibrium coords.
    """
    # Compute equilibrium Center of Mass (CoM)
    masses = [mass_b, mass_b, mass_b, mass_b, mass_a]
    equilibrium_com = np.sum(
        np.array([mass * vec for mass, vec in zip(masses, atoms)]), axis=0, dtype=float
    )
    equilibrium_com /= np.sum(masses)

    # Check displaced CoM
    displaced_com = np.sum(
        np.array([mass * vec for mass, vec in zip(masses, atoms + salc)]),
        axis=0,
        dtype=float,
    )
    displaced_com /= np.sum(masses)

    if np.allclose(equilibrium_com, displaced_com, atol=0.001):
        validation_str = "(✓)"
    else:
        validation_str = "(x)"

    print(
        f"{name}: Equilibrium CoM: {equilibrium_com} vs Displaced CoM: {displaced_com} {validation_str}"
    )
    return equilibrium_com, displaced_com


if __name__ == "__main__":
    # --------------------------------------
    # -------------SHOW REPRES.-------------
    # --------------------------------------
    compute_representations()
    # --------------------------------------
    # ------------ IRREP. A1 ---------------
    # --------------------------------------
    # A1-1
    displacement, irrep = np.zeros(15), "A1"
    displacement[0] = 1  # Atom 1
    salcs_a11 = project_onto_irrep(displacement, irrep)

    # A1-2
    displacement, irrep = np.zeros(15), "A1"
    displacement[2] = 1  # Atom 1
    salcs_a12 = project_onto_irrep(displacement, irrep)

    # A1-3
    displacement, irrep = np.zeros(15), "A1"
    displacement[14] = 1  # Atom 5
    salcs_a13 = project_onto_irrep(displacement, irrep)

    # --------------------------------------
    # ------------ IRREP. A2 ---------------
    # --------------------------------------
    # A2-1
    displacement, irrep = np.zeros(15), "A2"
    displacement[0] = 1  # Atom 1
    displacement[3] = 1  # Atom 2
    salcs_a21 = project_onto_irrep(displacement, irrep)

    # --------------------------------------
    # ------------ IRREP. B1 ---------------
    # --------------------------------------
    # B1-1
    displacement, irrep = np.zeros(15), "B1"
    displacement[0] = 1  # Atom 1
    displacement[3] = 1  # Atom 2
    salcs_b11 = project_onto_irrep(displacement, irrep)

    # B1-2
    displacement, irrep = np.zeros(15), "B1"
    displacement[2] = 1  # Atom 1
    displacement[5] = -1  # Atom 2
    salcs_b12 = project_onto_irrep(displacement, irrep)

    # --------------------------------------
    # ------------ IRREP. B2 ---------------
    # --------------------------------------
    # B2-1
    displacement, irrep = np.zeros(15), "B2"
    displacement[0] = 1  # Atom 1
    displacement[3] = 1  # Atom 2
    salcs_b21 = project_onto_irrep(displacement, irrep)

    # --------------------------------------
    # ------------ IRREP. E ----------------
    # --------------------------------------
    # E-1
    displacement, irrep = np.zeros(15), "E"
    displacement[0] = 1  # Atom 1
    displacement[3] = 1  # Atom 2
    salcs_e1 = project_onto_irrep(displacement, irrep)

    # E-2
    displacement, irrep = np.zeros(15), "E"
    displacement[1] = 1  # Atom 1
    displacement[4] = 1  # Atom 2
    salcs_e2 = project_onto_irrep(displacement, irrep)

    # E-3
    displacement, irrep = np.zeros(15), "E"
    displacement[0] = 1  # Atom 1
    displacement[3] = -1  # Atom 2
    salcs_e3 = project_onto_irrep(displacement, irrep)

    # E-4
    displacement, irrep = np.zeros(15), "E"
    displacement[1] = -1  # Atom 1
    displacement[4] = 1  # Atom 2
    salcs_e4 = project_onto_irrep(displacement, irrep)

    # E-5
    displacement, irrep = np.zeros(15), "E"
    displacement[2] = 1  # Atom 1
    displacement[5] = -1  # Atom 2
    salcs_e5 = project_onto_irrep(displacement, irrep)

    # E-6
    displacement, irrep = np.zeros(15), "E"
    displacement[2] = 1  # Atom 1
    displacement[5] = 1  # Atom 2
    salcs_e6 = project_onto_irrep(displacement, irrep)

    # E-7
    displacement, irrep = np.zeros(15), "E"
    displacement[0] = -1  # Atom 1
    displacement[1] = 1  # Atom 1
    displacement[3] = 1  # Atom 2
    displacement[4] = -1  # Atom 2
    salcs_e7 = project_onto_irrep(displacement, irrep)

    # E-8
    displacement, irrep = np.zeros(15), "E"
    displacement[0] = 1  # Atom 1
    displacement[1] = 1  # Atom 1
    displacement[3] = -1  # Atom 2
    displacement[4] = -1  # Atom 2
    salcs_e8 = project_onto_irrep(displacement, irrep)

    # E-9
    displacement, irrep = np.zeros(15), "E"
    displacement[12] = 1  # Atom 5
    salcs_e9 = project_onto_irrep(displacement, irrep)

    # E-10
    displacement, irrep = np.zeros(15), "E"
    displacement[13] = 1  # Atom 5
    salcs_e10 = project_onto_irrep(displacement, irrep)

    # --------------------------------------
    # --------------- MODES ----------------
    # --------------------------------------
    salcs = {
        "A1": np.array([salcs_a11, salcs_a12, salcs_a13]),
        "A2": np.array([salcs_a21]),
        "B1": np.array([salcs_b11, salcs_b12]),
        "B2": np.array([salcs_b21]),
        "E": np.array(
            [
                salcs_e1,
                salcs_e2,
                salcs_e3,
                salcs_e4,
                salcs_e5,
                salcs_e6,
                salcs_e7,
                salcs_e8,
                salcs_e9,
                salcs_e10,
            ]
        ),
    }

    # -----------
    # Modes in A1
    # -----------
    # Vibrations
    irrep = "A1"
    vib1_a1 = salcs["A1"][0]
    vib2_a1 = (m_a / (4 * m_b)) * salcs["A1"][1] - salcs["A1"][2]
    compute_center_of_mass(salc=vib1_a1, name="Vib. (A1)")
    compute_center_of_mass(vib2_a1, name="Vib. (A1)")

    # Translation
    trans_a1 = salcs["A1"][1] + salcs["A1"][2]
    compute_center_of_mass(trans_a1, name="Tra. (A1)")
    print("\n")

    # -----------
    # Modes in A2
    # -----------
    irrep = "A2"
    rot_a2 = salcs["A2"][0]
    compute_center_of_mass(rot_a2, name="Rot. (A2)")
    print("\n")

    # -----------
    # Modes in B1
    # -----------
    irrep = "B1"
    vib1_b1 = salcs["B1"][0]
    vib2_b1 = salcs["B1"][1]
    compute_center_of_mass(vib1_b1, name="Vib. (B1)")
    compute_center_of_mass(vib2_b1, name="Vib. (B1)")
    print("\n")

    # -----------
    # Modes in B2
    # -----------
    irrep = "B2"
    vib1_b2 = salcs["B2"][0]
    compute_center_of_mass(vib1_b2, name="Vib. (B2)")
    print("\n")

    # ----------
    # Modes in E
    # ----------
    # Vibrations
    irrep = "E"
    vib1_e = salcs["E"][2]
    vib2_e = salcs["E"][3]
    vib3_e = salcs["E"][2] + salcs["E"][3]
    vib4_e = salcs["E"][2] - salcs["E"][3]
    compute_center_of_mass(vib1_e, name="Vib. (E)")
    compute_center_of_mass(vib2_e, name="Vib. (E)")
    compute_center_of_mass(vib3_e, name="Vib. (E)")
    compute_center_of_mass(vib4_e, name="Vib. (E)")

    # Translations
    trans1_e = salcs["E"][0] + salcs["E"][8]
    trans2_e = salcs["E"][1] + salcs["E"][9]
    compute_center_of_mass(trans1_e, name="Tra. (E)")
    compute_center_of_mass(trans2_e, name="Tra. (E)")

    # Rotations
    com_z = a * m_a / (4 * m_b + m_a)
    alpha = com_z / b
    rot1_e = (
        salcs["E"][5]
        + alpha * salcs["E"][0]
        + alpha * salcs["E"][1]
        - alpha * (4 * m_b / m_a) * (salcs["E"][8] + salcs["E"][9])
    )

    rot2_e = (
        salcs["E"][4]
        + alpha * salcs["E"][0]
        - alpha * salcs["E"][1]
        + alpha * (4 * m_b / m_a) * (salcs["E"][9] - salcs["E"][8])
    )
    compute_center_of_mass(rot1_e, name="Rot. (E)")
    compute_center_of_mass(rot2_e, name="Rot. (E)")
