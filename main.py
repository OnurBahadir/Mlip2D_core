"""
main.py - full workflow for one 2D material, every parameter written out.

    1. structure        (ase.build or a CIF file)
    2. calculator       (MACE)
    3. relaxation       relax.relax
    4. phonons          phonon.calculate_phonon + figures
    5. electronic       band.py (GPAW) + figures
    6. molecular dyn.   md.md + snapshots + figures

Switch steps on/off with the RUN_* flags below. Every step writes its results
to RESULTS, so a later step can run alone: if RUN_RELAX is False the relaxed
structure is read back from results/relax/<NAME>.extxyz.

Run from this folder:
    python main.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from ase.io import read

import figure
import relax

# ============================================================
# 0. WHAT TO RUN AND WHERE
# ============================================================
NAME = "graphene"              # label used in every file name
RESULTS = "results"            # top output folder

RUN_RELAX = True
RUN_PHONON = True
RUN_BAND = True                # needs GPAW (Linux / Colab)
RUN_MD = True

DIR_RELAX = os.path.join(RESULTS, "relax")
DIR_PHONON = os.path.join(RESULTS, "phonon")
DIR_BAND = os.path.join(RESULTS, "band", NAME)
DIR_MD = os.path.join(RESULTS, "md")
DIR_FIG = os.path.join(RESULTS, "figures")


# ============================================================
# 1. STRUCTURE
# ============================================================
# a) from ase.build
from ase.build import graphene

atoms = graphene(formula="C2",     # chemical formula of the 2-atom cell
                 a=2.46,           # lattice constant, A (starting guess)
                 thickness=0.0,    # buckling, A (0 = flat)
                 size=(1, 1, 1),   # repetitions
                 vacuum=10)        # vacuum on EACH side along z, A (c = 20 A)
atoms.pbc = True                   # periodic in all three directions (vacuum along z)

# b) or from a CIF file
# atoms = read("structures/ScSI.cif")
# atoms.pbc = True

# c) or from fractional coordinates
# atoms = relax.build_2d(["Sc", "Sc", "S", "S", "I", "I"],
#                        [(0.5, 0.0, 0.56), (0.0, 0.5, 0.64), (0.5, 0.5, 0.57),
#                         (0.0, 0.0, 0.63), (0.0, 0.0, 0.48), (0.5, 0.5, 0.72)],
#                        cell=[3.9, 5.2, 30.0])


# ============================================================
# 2. CALCULATOR
# ============================================================
from mace.calculators import mace_mp

calc = mace_mp(model="medium-omat-0",   # foundation model name (downloaded automatically)
                                        # or a file: "/path/MACE-matpes-r2scan-omat-ft.model"
               dispersion=True,         # D3 dispersion correction (needs torch-dftd)
               default_dtype="float64", # float64 for relaxation / phonons, float32 is faster for MD
               device="cpu")            # "cuda" on a GPU


# ============================================================
# 3. RELAXATION
# ============================================================
if RUN_RELAX:
    atoms = relax.relax(atoms, calc,
                        name=NAME,            # output file names
                        fmax=0.001,           # force criterion of the final stage (LBFGS + cell), eV/A
                        fire_fmax=0.05,       # force criterion of the first stage (FIRE, ions only), eV/A
                        steps=5000,           # maximum steps per stage
                        mask=None,            # cell components to relax (Voigt xx, yy, zz, yz, xz, xy);
                                              # None: a, b (+ in-plane angle for non-rectangular cells)
                        write_files=True,     # write <NAME>.cif and <NAME>.extxyz
                        trajectory=True,      # write <NAME>_relax.traj
                        outdir=DIR_RELAX)     # output folder
else:
    atoms = read(os.path.join(DIR_RELAX, f"{NAME}.extxyz"))
    atoms.calc = None

print(f"2D lattice: {relax.lattice_2d(atoms)}, {len(atoms)} atoms")

# rectangular cell for tension / Cij(T) (x = zigzag, y = armchair for honeycomb lattices)
# atoms_rect = relax.to_rectangular(atoms)


# ============================================================
# 4. PHONONS
# ============================================================
if RUN_PHONON:
    import phonon
    import phononfigure

    ph = phonon.calculate_phonon(atoms, calc,
                                 N_supercell=6,                # in-plane supercell: N -> NxNx1, or (n1, n2), or 3x3
                                 displacement_distance=0.01,   # finite displacement, A
                                 npoints=200,                  # q points per path segment (and check-mesh size)
                                 path=None,                    # None: standard path of the 2D lattice
                                 labels=None,                  #   (hexagonal G-M-K-G, rectangular G-X-S-Y-G-S)
                                 dos_mesh=(50, 50, 1),         # q mesh for the DOS / PDOS
                                 sigma_dos=0.05,               # DOS smearing, THz
                                 symprec=1e-5,                 # symmetry tolerance
                                 primitive_matrix="auto")      # phonopy primitive cell

    phonon.save_phonon(ph, NAME,
                       outdir=DIR_PHONON)    # writes <NAME>_band.yaml, _total_dos.dat, _element_pdos.dat, _phonopy.yaml

    figure.plot_phonon(ph,
                       ref_ph=None,                  # optional reference dispersion (q, f) to overlay
                       ylim=None,                    # (fmin, fmax) THz; None: automatic
                       filepath=os.path.join(DIR_FIG, f"{NAME}_phonon"),
                       formats=("png", "pdf"))

    figure.plot_phonon_dos(ph,
                           xlim_dos=None,                    # (0, max) of the PhDOS axis; None: automatic
                           xticks_dos=None,                  # PhDOS tick positions
                           ylim=None,                        # frequency range, THz
                           element_colors_override=None,     # e.g. {"C": "#34A853"}
                           filepath=os.path.join(DIR_FIG, f"{NAME}_phonon_dos"),
                           formats=("png", "pdf"))

    phononfigure.plot_band_dos(DIR_PHONON, NAME,             # reads the save_phonon files
                               ylim=None,                    # frequency range, THz
                               labels=None,                  # tick labels if band.yaml has none
                               colors=None,                  # {element: colour}
                               xmax_dos=None,                # PhDOS axis limit
                               legend_loc="inside",          # "inside", "right" or "top"
                               outdir=DIR_FIG,
                               formats=("png", "pdf"))


# ============================================================
# 5. ELECTRONIC STRUCTURE (GPAW)
# ============================================================
if RUN_BAND:
    import band
    import bandfigure

    band.groundState(atoms,
                     encut=600,                                  # plane-wave cutoff, eV
                     kpts_gs={"size": (12, 12, 1), "gamma": True},  # SCF k mesh
                     sigma=0.05,                                 # Fermi-Dirac smearing, eV
                     xc="PBE",                                   # functional
                     setups=None,                                # Hubbard U, e.g. {"Sc": ":d,4.0"}
                     spinpol=False,                              # spin polarisation
                     outdir=DIR_BAND)                            # gs.gpw, gs.txt, input.cif

    band.band(atoms,
              gs=None,              # ground-state file; None: <DIR_BAND>/gs.gpw
              path=None,            # None: standard path of the 2D lattice; or e.g. "GMKG", "GXSYGS"
              npoints=60,           # k points along the whole path
              nbands=16,            # bands to compute (graphene: 4 occupied)
              outdir=DIR_BAND)      # bands.json

    band.DOS(gs=None,
             name=NAME,
             width=0.05,            # Gaussian broadening, eV
             npts=2000,             # energy grid points
             outdir=DIR_BAND)       # dos.json

    band.band_summary(gs=None,
                      bands_json=None,   # None: <DIR_BAND>/bands.json
                      outdir=DIR_BAND)   # summary.json: E_F, VBM, CBM, gap, vacuum level

    bandfigure.plot_band_dos(DIR_BAND,
                             name=NAME,
                             reference="auto",       # energy zero: "auto", "fermi", "vbm", "vacuum"
                             ylim=(-3.0, 3.0),       # energy range, eV
                             colors=None,            # {element: colour}
                             pdos_mode="element",    # "element" or "orbital"
                             pdos_channels=None,     # for "orbital", e.g. {"C": "p"}
                             annotate_gap=True,      # write E_g in the gap
                             legend_loc="inside",
                             outdir=DIR_FIG,
                             formats=("png", "pdf"))

    figure.plot_band(os.path.join(DIR_BAND, "bands.json"),
                     output_file=os.path.join(DIR_FIG, f"{NAME}_band"),
                     ylim=(-3, 3),           # energy range around E_F, eV
                     reference=None,         # None: E_F; or an energy in eV
                     formats=("png", "pdf"))


# ============================================================
# 6. MOLECULAR DYNAMICS
# ============================================================
if RUN_MD:
    import md
    import traj2cif

    TEMPERATURES = [300]           # K; one run per temperature
    TIMESTEP = 1.0                 # fs
    LOGINTERVAL = 10               # steps between saved frames / log lines

    for T in TEMPERATURES:
        md.md(atoms, calc,
              name=NAME,
              T_sim=T,                   # temperature, K
              timestep=TIMESTEP,         # fs
              steps=7000,                # number of MD steps (7 ps at 1 fs)
              friction=0.01,             # Langevin friction, 1/fs
              loginterval=LOGINTERVAL,   # steps between frames in <NAME>_<T>K.traj / .txt
              supercell=None,            # (n1, n2, 1); None: both lengths >= 19 A (graphene 8x8x1)
              print_interval=200,        # steps between screen updates
              seed=1,                    # random seed (velocities and noise)
              outdir=DIR_MD)

        traj2cif.traj_to_cif(os.path.join(DIR_MD, f"{NAME}_{T:g}K.traj"),
                             times_ps=[1, 2, 3, 4, 5, 6, 7],   # snapshot times, ps
                             timestep_fs=TIMESTEP,
                             loginterval=LOGINTERVAL,
                             prefix=None,                      # None: <NAME>_<T>K
                             outdir=os.path.join(DIR_MD, "snapshots"))

    logs = [os.path.join(DIR_MD, f"{NAME}_{T:g}K.txt") for T in TEMPERATURES]
    figure.plot_md_temperature(logs,
                               labels=[f"{T:g} K" for T in TEMPERATURES],
                               colors=None,              # one colour per file; None: default palette
                               column="Epot[eV]",        # "Epot[eV]", "Etot[eV]", "Ekin[eV]" or "T[K]"
                               per_atom=None,            # divide energies by this number of atoms
                               ymin=None, ymax=None,     # y range; None: automatic
                               filepath=os.path.join(DIR_FIG, f"{NAME}_md_energy"),
                               formats=("png", "pdf"))
    figure.plot_md_temperature(logs,
                               labels=[f"{T:g} K" for T in TEMPERATURES],
                               column="T[K]",
                               filepath=os.path.join(DIR_FIG, f"{NAME}_md_temperature"),
                               formats=("png", "pdf"))

print("done")
