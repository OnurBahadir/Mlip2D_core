"""
Example workflow: the same calls for a rectangular layer (ScTeI, built from
fractional coordinates) and a hexagonal one (MoS2 from ase.build).

main.py is the same workflow for one material with every parameter written
out; this file loops over two materials with mostly default parameters.

Run from the repository root:
    python examples/workflow.py

Comment out the steps you do not need; phonons and MD are the slow ones.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from ase.build import mx2
from mace.calculators import mace_mp

import figure
import md
import phonon
import phononfigure
import relax
import traj2cif

# Foundation models are downloaded automatically by name ("medium-omat-0",
# "medium-mpa-0", ...); a local file path works too.
calc = mace_mp(model="medium-omat-0", dispersion=False, default_dtype="float64")

# ---- structures --------------------------------------------------------------
ScTeI = relax.build_2d(
    ["Sc", "Sc", "Te", "Te", "I", "I"],
    [(0.5, 0.0, 0.56255), (0.0, 0.5, 0.63786), (0.5, 0.5, 0.57356),
     (0.0, 0.0, 0.62684), (0.0, 0.0, 0.48197), (0.5, 0.5, 0.71844)],
    cell=[4.0, 5.7, 30.0],
)
MoS2 = mx2("MoS2", a=3.18, vacuum=10)
# or: from ase.io import read; ScSI = read("ScSI.cif")

materials = {"ScTeI": ScTeI, "MoS2": MoS2}

for name, atoms in materials.items():
    # ---- relax ---------------------------------------------------------------
    atoms = relax.relax(atoms, calc, name=name, outdir="results/relax")

    # ---- phonons -------------------------------------------------------------
    ph = phonon.calculate_phonon(atoms, calc, N_supercell=4,
                                 displacement_distance=0.015, npoints=200)
    phonon.save_phonon(ph, name, outdir="results/phonon")
    figure.plot_phonon_dos(ph, filepath=f"results/figures/{name}_phonon_dos")
    phononfigure.plot_band_dos("results/phonon", name, outdir="results/figures")

    # ---- MD (thermal stability) ---------------------------------------------
    md.md(atoms, calc, name=name, T_sim=300, steps=5000, outdir="results/md")
    traj2cif.traj_to_cif(f"results/md/{name}_300K.traj", times_ps=[1, 2, 3, 4],
                         outdir="results/md")
    figure.plot_md_temperature([f"results/md/{name}_300K.txt"], labels=["300 K"],
                               filepath=f"results/figures/{name}_md_energy")

    # ---- electronic structure (GPAW, Linux/Colab) -----------------------------
    # import band, bandfigure
    # setups = {"Sc": ":d,4.0"} if "Sc" in atoms.get_chemical_symbols() else None
    # out = f"results/band/{name}"
    # band.groundState(atoms, setups=setups, outdir=out)
    # band.band(atoms, outdir=out)               # path from the 2D lattice
    # band.DOS(outdir=out, name=name)
    # band.band_summary(outdir=out)
    # bandfigure.plot_band_dos(out, outdir="results/figures")
