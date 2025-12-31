<div align="center">

# a4b-molecule-modes

</div>

A symmetry study of a fictitious 5 atoms molecule which geometry transforms like [C4v point group](https://cryst.ehu.es/cgi-bin/rep/programs/sam/point.py?sg=99&num=13).
First, we define the symmetry operations and detail the character table. Then, we compute the different representations of the group, i.e.,
vector, axial, mechanical and vibrational. Finally, we identity the symmetry adapted coordinates from which we build the different eigenmodes
of our molecule: translations, rotations and vibrations.

Both symmetry adapted coordinates and eigenmodes are classified by irrep. under which
they transform. One could expect to find those in directories: `./ab4-molecule-modes/coordinates` and `./ab4-molecule-modes/modes`.

<div align="center">
<table>
  <tr>
    <td align="center">
      <img src="AB4-molecule-modes/modes/A1/vib-1-A1.png" width="300">
      <br>
    </td>
    <td align="center">
      <img src="AB4-molecule-modes/modes/E/rot-1-E.png" width="300">
      <br>
    </td>
    <td align="center">
      <img src="AB4-molecule-modes/modes/B1/vib-1-B1.png" width="300">
      <br>
    </td>
  </tr>
</table>
</div>

<div align="center">

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) ![LaTeX](https://img.shields.io/badge/latex-%23008080.svg?style=for-the-badge&logo=latex&logoColor=white) ![LICENSE](https://img.shields.io/github/license/antoinedelagrave/ab4-molecule-modes?color=blue&style=for-the-badge) ![release](https://img.shields.io/github/v/tag/antoinedelagrave/ab4-molecule-modes?color=%23FF7F50&style=for-the-badge)

</div>

# Table of contents

[Requirements](#requirements)

[Functionalities](#functionalities)

[Todo](#todo)

# Requirements

A Python 3.10+ interpreter and virtual environnment. One could use the `pyproject.toml` or `requirements.txt`
files to automatically build an appropriate virtual environnement using the command(s):
```bash
pip install -r requirements.txt
# if using poetry:
poetry install
# or uv:
uv pip sync pyproject.toml
```

If having any issue with [poetry](https://python-poetry.org/docs/cli/#install) or
[uv](https://docs.astral.sh/uv/concepts/projects/sync/), refer to respective official documentation.

# Functionalities

- `./ab4-molecule-modes/ab4_molecule.py`: Matplotlib template figure of the molecule in equilibrium state.

- `./ab4-molecule-modes/main.py`: Contains the mathematical implementations needed for computing/plotting the representations
and eigenmodes of the molecule.

- `./ab4-molecule-modes/coordinates/`: Contains the symmetry adapted coordinates of the molecule, sorted by irrep.

- `./ab4-molecule-modes/modes/`: Contains the eigenmodes (3 translations, 3 rotations and 9 vibrations) of the molecule, also sorted by irrep.

# Todo

- [ ] Animate the modes
