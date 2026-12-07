"""
Harmonic phonons of 2D layers with phonopy and any ASE calculator.

Usage:
    import phonon
    ph = phonon.calculate_phonon(ScSI, calc, N_supercell=4,
                                 displacement_distance=0.015, npoints=1000)
    phonon.save_phonon(ph, "ScSI", outdir="phonon_results")   # for phononfigure.py

    # hexagonal layer: the path (G-M-K-G) is found automatically
    ph = phonon.calculate_phonon(MoS2, calc, N_supercell=5)

The band path defaults to the standard one of the 2D Bravais lattice of the
phonopy primitive cell (ASE's 2D lattice detection): G-X-S-Y-G-S for
rectangular cells (the path used for ScSI), G-M-K-G for hexagonal ones, etc.
"""
import os
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.cell import Cell
from phonopy.api_phonopy import Phonopy
from phonopy.phonon.band_structure import get_band_qpoints_and_path_connections
from phonopy.structure.atoms import PhonopyAtoms
from tqdm import tqdm

IMAG_TOL = 0.1      # THz; more negative than this counts as an imaginary mode


def calculate_fc2_phonopy_set(
    phonons: Phonopy,
    calculator: Calculator,
    log: bool = True,
    pbar_kwargs: dict[str, Any] = {},
) -> np.ndarray:
    """Forces on all displaced supercells (the FC2 force set)."""
    forces = []
    nat = len(phonons.supercell)

    for sc in tqdm(
        phonons.supercells_with_displacements,
        desc=f"FC2 calculation: {get_chemical_formula(phonons)}",
        **pbar_kwargs,
    ):
        if sc is not None:
            atoms = Atoms(sc.symbols, cell=sc.cell, positions=sc.positions, pbc=True)
            atoms.calc = calculator
            f = atoms.get_forces()
        else:
            f = np.zeros((nat, 3))
        forces.append(f)

    force_set = np.array(forces)
    phonons.forces = force_set
    return force_set


def init_phonopy(
    atoms: Atoms,
    fc2_supercell: np.ndarray | None = None,
    primitive_matrix: Any = "auto",
    log: str | Path | bool = True,
    symprec: float = 1e-5,
    displacement_distance: float = 0.03,
    **kwargs: Any,
) -> Phonopy:
    """Phonopy object with the displacements generated."""
    log_level = 1 if log else 0

    if fc2_supercell is not None:
        _fc2_supercell = fc2_supercell
    elif "fc2_supercell" in atoms.info:
        _fc2_supercell = atoms.info["fc2_supercell"]
    else:
        raise ValueError(
            f'{atoms.get_chemical_formula(mode="metal")}: "fc2_supercell" was not '
            "found in atoms.info and was not provided as an argument."
        )

    phonons = aseatoms2phonopy(
        atoms,
        fc2_supercell=_fc2_supercell,
        primitive_matrix=primitive_matrix,
        symprec=symprec,
        log_level=log_level,
        **kwargs,
    )
    phonons.generate_displacements(distance=displacement_distance)
    return phonons


def get_fc2_and_freqs(
    phonons: Phonopy,
    calculator: Calculator | None = None,
    q_mesh: np.ndarray | None = None,
    symmetrize_fc2=True,
    log: str | Path | bool = True,
    pbar_kwargs: dict[str, Any] = {"leave": False},
    **kwargs: Any,
) -> tuple[Phonopy, np.ndarray, np.ndarray]:
    """Force constants from the calculator, optionally frequencies on a q mesh."""
    if calculator is None:
        raise ValueError(
            f'{get_chemical_formula(phonons)}: no "calculator" was provided for the '
            "FC2 force set."
        )

    fc2_set = calculate_fc2_phonopy_set(phonons, calculator, log=log, pbar_kwargs=pbar_kwargs)

    phonons.produce_force_constants(show_drift=False)
    if symmetrize_fc2:
        phonons.symmetrize_force_constants(show_drift=False)

    if q_mesh is not None:
        phonons.run_mesh(q_mesh, **kwargs)
        freqs = phonons.get_mesh_dict()["frequencies"]
    else:
        freqs = []
    return phonons, fc2_set, freqs


def load_force_sets(phonons: Phonopy, fc2_set: np.ndarray) -> Phonopy:
    phonons.forces = fc2_set
    phonons.produce_force_constants()
    phonons.symmetrize_force_constants()
    return phonons


# ============================================================
# HELPERS
# ============================================================

def aseatoms2phonoatoms(atoms):
    return PhonopyAtoms(atoms.symbols, cell=atoms.cell, positions=atoms.positions)


def phonoatoms2aseatoms(phonoatoms):
    return Atoms(phonoatoms.symbols, cell=phonoatoms.cell,
                 positions=phonoatoms.positions, pbc=True)


def aseatoms2phonopy(atoms, fc2_supercell, primitive_matrix=None, nac_params=None,
                     symprec=1e-5, **kwargs) -> Phonopy:
    unitcell = aseatoms2phonoatoms(atoms)
    phonons = Phonopy(
        unitcell=unitcell,
        supercell_matrix=fc2_supercell,
        primitive_matrix=primitive_matrix,
        symprec=symprec,
        **kwargs,
    )
    if nac_params is not None:        # set afterwards: phonopy >= 3 has no such argument
        phonons.nac_params = nac_params
    return phonons


def phonopy2aseatoms(phonons: Phonopy) -> Atoms:
    phonopy_atoms = phonons.unitcell
    atoms = Atoms(phonopy_atoms.symbols, cell=phonopy_atoms.cell,
                  positions=phonopy_atoms.positions, pbc=True)
    if phonons.supercell_matrix is not None:
        atoms.info["fc2_supercell"] = phonons.supercell_matrix
    if phonons.primitive_matrix is not None:
        atoms.info["primitive_matrix"] = phonons.primitive_matrix
    if phonons.mesh_numbers is not None:
        atoms.info["q_mesh"] = phonons.mesh_numbers
    return atoms


def get_chemical_formula(phonons: Phonopy, mode="metal", **kwargs):
    unitcell = phonons.unitcell
    atoms = Atoms(unitcell.symbols, cell=unitcell.cell, positions=unitcell.positions, pbc=True)
    return atoms.get_chemical_formula(mode=mode, **kwargs)


def load_phonopy(yaml_file, **kwargs):
    from phonopy.cui.load import load
    return load(yaml_file, **kwargs)


def supercell_matrix_2d(N_supercell):
    """int N -> diag(N, N, 1); (n1, n2) or (n1, n2, 1) -> diagonal; 3x3 as given."""
    m = np.asarray(N_supercell)
    if m.ndim == 0:
        return np.diag([int(m), int(m), 1])
    if m.shape in ((2,), (3,)):
        return np.diag([int(m[0]), int(m[1]), 1])
    if m.shape == (3, 3):
        return m.astype(int)
    raise ValueError(f"N_supercell must be an int, (n1, n2[, 1]) or 3x3; got {N_supercell}")


def _ascii_label(label):
    """Labels are stored as ASCII ('G' for Gamma), so phonopy can write band.yaml
    with any system encoding; the figure modules draw 'G' as a Greek Gamma."""
    return "G" if label in ("G", "Gamma", r"$\Gamma$", "Γ") else label


def default_band_path(phonons):
    """
    Standard path of the 2D lattice of the phonopy PRIMITIVE cell (the q
    points phonopy expects are fractional coordinates of its reciprocal
    lattice). Returns (band_paths, labels) in the format of
    get_band_qpoints_and_path_connections.
    """
    cell = Cell(np.array(phonons.primitive.cell))
    bp = cell.bandpath(npoints=0, pbc=[True, True, False])
    sp = bp.special_points
    band_paths, labels = [], []
    for piece in bp.path.split(","):
        names = _split_labels(piece)
        band_paths.append([list(np.asarray(sp[n], dtype=float)) for n in names])
        labels += [_ascii_label(n) for n in names]
    return band_paths, labels


def _split_labels(path):
    """'GXSYG' -> ['G', 'X', 'S', 'Y', 'G']; handles digits like 'X1'."""
    names = []
    for ch in path:
        if ch.isdigit() and names:
            names[-1] += ch
        else:
            names.append(ch)
    return names


def calculate_phonon(atoms, calc, N_supercell=4, sigma_dos=0.05,
                     displacement_distance=0.01, npoints=100, path=None,
                     labels=None, dos_mesh=(50, 50, 1), symprec=1e-5,
                     primitive_matrix="auto"):
    """
    Force constants, band structure, total and projected DOS.

    atoms                   relaxed unit cell (same calculator, ideally)
    calc                    ASE calculator
    N_supercell             in-plane supercell: N -> NxNx1, (n1, n2), or a 3x3
                            matrix
    displacement_distance   finite displacement, A
    npoints                 q points per band segment, and the in-plane size
                            of the mesh used for the imaginary-mode check
    path, labels            band path as phonopy band_paths (list of paths,
                            each a list of fractional q points of the
                            primitive cell) with one label per point, or as
                            the older list of [start, end] segments; None
                            uses the standard path of the 2D lattice
    dos_mesh                q mesh for the DOS / PDOS
    sigma_dos               Gaussian smearing of the DOS, THz

    Returns the Phonopy object (band structure, total DOS and PDOS computed).
    """
    phonons = init_phonopy(
        atoms=atoms,
        fc2_supercell=supercell_matrix_2d(N_supercell),
        primitive_matrix=primitive_matrix,
        displacement_distance=displacement_distance,
        symprec=symprec,
    )

    # force constants and frequencies on the check mesh
    phonons, fc2_set, freqs = get_fc2_and_freqs(
        phonons=phonons,
        calculator=calc,
        q_mesh=np.array([npoints, npoints, 1]),
        symmetrize_fc2=True,
    )

    if path is None or labels is None:
        path, labels = default_band_path(phonons)
    labels = [_ascii_label(lab) for lab in labels]
    print(f"  band path: {'-'.join(labels)}")

    qpoints, connections = get_band_qpoints_and_path_connections(path, npoints=npoints)
    phonons.run_band_structure(qpoints, path_connections=connections, labels=labels)

    # imaginary-frequency check on the mesh
    min_freq = float(np.min(phonons.get_mesh_dict()["frequencies"]))
    if min_freq < -IMAG_TOL:
        print(f"  Warning: imaginary frequency detected! Min frequency = {min_freq:.4f} THz")
    else:
        print(f"  All frequencies are real. Min frequency = {min_freq:.4f} THz")

    phonons.run_mesh(list(dos_mesh), is_mesh_symmetry=False, with_eigenvectors=True)
    phonons.run_total_dos(sigma=sigma_dos, freq_pitch=0.02)
    phonons.run_projected_dos(sigma=sigma_dos, freq_pitch=0.02)
    return phonons


def element_pdos(phonons):
    """(frequencies, {element: PDOS summed over that element's atoms})."""
    d = phonons.get_projected_dos_dict()
    freqs = np.asarray(d["frequency_points"])
    pdos = np.asarray(d["projected_dos"])
    if pdos.shape[0] != len(freqs):           # (n_atoms, n_freq) -> (n_freq, n_atoms)
        pdos = pdos.T
    # the PDOS is per atom of the PRIMITIVE cell
    symbols = list(phonons.primitive.symbols)
    out = {}
    for sym in dict.fromkeys(symbols):
        idx = [i for i, s in enumerate(symbols) if s == sym]
        out[sym] = pdos[:, idx].sum(axis=1)
    return freqs, out


def save_phonon(phonons, name, outdir="."):
    """
    Write the files phononfigure.py reads:
        <name>_band.yaml          phonopy band structure (with labels)
        <name>_total_dos.dat      frequency (THz), total DOS
        <name>_element_pdos.dat   frequency, one column per element
        <name>_phonopy.yaml       force constants etc., reload with load_phonopy
    """
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, name)

    phonons.band_structure.write_yaml(filename=f"{base}_band.yaml")

    d = phonons.get_total_dos_dict()
    np.savetxt(f"{base}_total_dos.dat",
               np.column_stack([d["frequency_points"], d["total_dos"]]),
               header="freq(THz) total_dos")

    freqs, pdos = element_pdos(phonons)
    np.savetxt(f"{base}_element_pdos.dat",
               np.column_stack([freqs, *pdos.values()]),
               header="freq(THz) " + " ".join(pdos))

    phonons.save(filename=f"{base}_phonopy.yaml", settings={"force_constants": True})
    print(f"  written {base}_band.yaml, _total_dos.dat, _element_pdos.dat, _phonopy.yaml")
