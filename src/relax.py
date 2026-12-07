"""
Structure preparation and relaxation for 2D materials.

Conventions used by every module of this repository
---------------------------------------------------
* The layer lies in the xy plane; the third cell vector is along z and holds
  the vacuum. Periodic boundary conditions are kept on in all three
  directions (the vacuum makes the z periodicity harmless), which is what
  MACE and most MLIP calculators expect.
* "x" and "y" mean the Cartesian axes. Tension along x/y and Cij(T) need a
  rectangular cell (a along x, b along y). Hexagonal or centred cells can be
  converted with to_rectangular(), which also defines armchair/zigzag as
  x/y for honeycomb lattices.

Usage:
    from ase.io import read
    from mace.calculators import mace_mp
    import relax

    calc = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float64")
    ScSI = read("ScSI.cif")
    ScSI = relax.relax(ScSI, calc, name="ScSI")

    from ase.build import mx2
    MoS2 = relax.relax(mx2("MoS2", a=3.18, vacuum=10), calc, name="MoS2")
    MoS2_rect = relax.to_rectangular(MoS2)        # for tension / Cij(T)
"""
import itertools
import os

import numpy as np
from ase import Atoms
from ase.build import make_supercell
from ase.filters import FrechetCellFilter
from ase.io import write
from ase.optimize import FIRE, LBFGS

# Voigt order xx, yy, zz, yz, xz, xy
MASK_RECTANGULAR = [True, True, False, False, False, False]  # a, b relax, angle fixed
MASK_INPLANE = [True, True, False, False, False, True]       # full in-plane cell


# ============================================================
# 2D CELL HELPERS
# ============================================================

def is_rectangular(atoms, tol=1e-6):
    """True if the cell is diagonal: a along x, b along y, c along z."""
    cell = np.array(atoms.get_cell())
    return float(np.abs(cell - np.diag(np.diag(cell))).max()) < tol


def require_rectangular(atoms, what="this calculation"):
    """Raise a helpful error when a rectangular (diagonal) cell is needed."""
    if not is_rectangular(atoms):
        raise ValueError(
            f"{what} needs a rectangular cell (a along x, b along y, c along z); "
            f"got\n{np.array(atoms.get_cell())}\n"
            "Convert it first with relax.to_rectangular(atoms)."
        )


def lattice_2d(atoms, eps=2e-4):
    """
    Name of the 2D Bravais lattice from ASE: 'HEX2D', 'RECT', 'CRECT',
    'SQR' or 'OBL'. Returns '?' if ASE cannot classify the cell.
    """
    try:
        return atoms.cell.get_bravais_lattice(pbc=[True, True, False], eps=eps).name
    except Exception:
        return "?"


def default_name(atoms):
    """Short label from the reduced formula, metals first, e.g. 'MoS2', 'ScIS'."""
    return atoms.get_chemical_formula(mode="metal", empirical=True)


def auto_supercell(atoms, min_length):
    """
    In-plane repetitions (n1, n2, 1) so that both supercell lengths are at
    least min_length (A). The defaults of the MD routines were chosen so that
    this reproduces the 5x4x1 (~20 A) and 10x8x1 (~40 A) cells used for ScSI.
    """
    a, b = atoms.cell.lengths()[:2]
    return (max(1, int(np.ceil(min_length / a - 1e-6))),
            max(1, int(np.ceil(min_length / b - 1e-6))), 1)


def to_rectangular(atoms, max_index=3, tol=1e-3, short_axis="x"):
    """
    Smallest rectangular supercell of a 2D cell (hexagonal, centred
    rectangular, ...), rotated so that the new a is along x and b along y.

    Searches integer combinations n1*a1 + n2*a2 with |n| <= max_index for two
    orthogonal in-plane vectors that span the smallest area. For a hexagonal
    cell the result is the usual sqrt(3) x 1 orthorhombic cell (twice the
    atoms); for honeycomb lattices x and y are then the zigzag and armchair
    directions. A cell that is already rectangular is returned as a copy.

    short_axis      'x' puts the shorter in-plane vector along x, 'y' along y.
    """
    if is_rectangular(atoms):
        return atoms.copy()

    cell = np.array(atoms.get_cell())
    a1, a2 = cell[0], cell[1]
    if abs(a1[2]) > 1e-6 or abs(a2[2]) > 1e-6 or abs(cell[2, 0]) > 1e-6 \
            or abs(cell[2, 1]) > 1e-6:
        raise ValueError("expected a 2D cell: a, b in the xy plane and c along z")

    rng = range(-max_index, max_index + 1)
    combos = [(i, j) for i, j in itertools.product(rng, rng) if (i, j) != (0, 0)]
    best = None
    for p, q in itertools.product(combos, combos):
        det = p[0] * q[1] - p[1] * q[0]
        if det <= 0:
            continue
        v1, v2 = p[0] * a1 + p[1] * a2, q[0] * a1 + q[1] * a2
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if abs(np.dot(v1, v2)) > tol * n1 * n2:
            continue
        key = (det, n1 + n2)
        if best is None or key < best[0]:
            best = (key, p, q)
    if best is None:
        raise ValueError(f"no rectangular supercell found with |n| <= {max_index}")

    _, p, q = best
    P = np.array([[p[0], p[1], 0], [q[0], q[1], 0], [0, 0, 1]])
    sc = make_supercell(atoms, P)
    v1, v2 = np.array(sc.get_cell())[:2]
    L1, L2 = np.linalg.norm(v1), np.linalg.norm(v2)
    frac = sc.get_scaled_positions()
    if (short_axis == "x") != (L1 <= L2):
        # rotate the layer by -90 deg about z (a proper rotation, no mirror):
        # old b goes to +x, old a to -y
        frac = np.column_stack([frac[:, 1], (1.0 - frac[:, 0]) % 1.0, frac[:, 2]])
        L1, L2 = L2, L1
    c = float(np.array(atoms.get_cell())[2, 2])
    out = Atoms(sc.get_chemical_symbols(), scaled_positions=frac,
                cell=np.diag([L1, L2, c]), pbc=atoms.pbc)
    out.set_tags(sc.get_tags())
    out.wrap()
    n_cells = int(round(abs(np.linalg.det(P.astype(float)))))
    print(f"  to_rectangular: {len(atoms)} -> {len(out)} atoms (x{n_cells}), "
          f"a = {L1:.4f} A (x), b = {L2:.4f} A (y)")
    return out


def build_2d(symbols, scaled_positions, cell, pbc=True):
    """
    Atoms from fractional coordinates, e.g.

        build_2d(["Sc", "Sc", "Te", "Te", "I", "I"],
                 [(0.5, 0.0, 0.563), (0.0, 0.5, 0.638), ...],
                 cell=[4.0, 5.7, 30.0])
    """
    return Atoms(symbols=symbols, scaled_positions=scaled_positions,
                 cell=cell, pbc=pbc)


# ============================================================
# RELAXATION
# ============================================================

def relax(atoms, calc, name=None, fmax=0.001, fire_fmax=0.05, mask=None,
          steps=5000, write_files=True, trajectory=True, outdir="."):
    """
    Two-stage relaxation: FIRE on the ions (fire_fmax), then LBFGS on the
    ions and the in-plane cell together (fmax, eV/A). The cell height and
    the out-of-plane cell components never change, so the vacuum stays.

    atoms           ASE Atoms (read from a CIF, built with build_2d, ...);
                    a relaxed copy is returned, the input is not modified
    calc            any ASE calculator (e.g. mace_mp(...))
    name            prefix of the output files; None uses the formula
    mask            Voigt mask of the cell degrees of freedom. None: a, b
                    only for a rectangular cell (keeps it orthorhombic),
                    a, b and the in-plane angle otherwise.
    write_files     write <name>.cif and <name>.extxyz
    trajectory      write <name>_relax.traj of the LBFGS stage
    """
    atoms = atoms.copy()
    atoms.calc = calc
    name = name or default_name(atoms)
    if mask is None:
        mask = MASK_RECTANGULAR if is_rectangular(atoms) else MASK_INPLANE
    os.makedirs(outdir, exist_ok=True)
    prefix = os.path.join(outdir, name)

    FIRE(atoms, logfile=None).run(fmax=fire_fmax, steps=steps)

    ecf = FrechetCellFilter(atoms, mask=mask)
    traj = f"{prefix}_relax.traj" if trajectory else None
    opt = LBFGS(ecf, trajectory=traj)
    converged = opt.run(fmax=fmax, steps=steps)

    a, b, c = atoms.cell.lengths()
    print(f"  {name}: a = {a:.4f} A, b = {b:.4f} A, c = {c:.2f} A, "
          f"gamma = {atoms.cell.angles()[2]:.2f} deg, "
          f"E = {atoms.get_potential_energy():.4f} eV, lattice {lattice_2d(atoms)}"
          f"{'' if converged else '   (NOT CONVERGED)'}")

    if write_files:
        write(f"{prefix}.cif", atoms)
        write(f"{prefix}.extxyz", atoms)
    return atoms
