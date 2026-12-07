"""
Electronic structure of 2D layers with GPAW (PBE / PBE+U): ground state,
band structure, DOS/PDOS, band edges and vacuum level, and the diagonalised
calculator for optics.

Usage:
    import band
    band.groundState(ScSI, setups={"Sc": ":d,4.0"}, outdir="band/ScSI")   # PBE+U on Sc-d
    band.band(ScSI, outdir="band/ScSI")                # path from the 2D lattice
    band.DOS(outdir="band/ScSI", name="ScSI")
    band.band_summary(outdir="band/ScSI")
    # -> bandfigure.plot_band_dos("band/ScSI")

    band.groundState(MoS2, outdir="band/MoS2")          # plain PBE, G-M-K-G path

All files of one system go to `outdir`:
    gs.gpw, gs.txt          ground state
    bands.json, band.txt    band structure (ASE BandStructure)
    dos.json                total DOS and element PDOS
    summary.json            E_F, VBM, CBM, gap, vacuum level
    input.cif               the structure (atom count for DOS comparisons)
"""
import json
import os

import numpy as np
from ase.io import write
from gpaw import GPAW, PW, FermiDirac

PBC_2D = [True, True, False]


def _p(outdir, fname):
    return os.path.join(outdir, fname)


def groundState(atoms, encut=600, kpts_gs={'size': (8, 8, 1), 'gamma': True},
                sigma=0.05, xc='PBE', setups=None, spinpol=False,
                outdir=".", **gpaw_kwargs):
    """
    Self-consistent ground state; writes <outdir>/gs.gpw.

    encut       plane-wave cutoff, eV
    kpts_gs     GPAW k-point specification, e.g. {'size': (8, 8, 1), 'gamma':
                True} or {'density': 6.0, 'gamma': True} for any cell
    setups      None for plain PAW; a dict for Hubbard U, e.g.
                {'Sc': ':d,4.0'} (U = 4 eV on Sc-d, as used for ScXI)
    spinpol     True for magnetic / doped systems (set initial magnetic
                moments on `atoms` as usual)
    gpaw_kwargs anything else passed to GPAW (mixer, maxiter, ...)

    Returns the total energy (eV).
    """
    os.makedirs(outdir, exist_ok=True)
    atoms = atoms.copy()
    atoms.pbc = PBC_2D
    write(_p(outdir, "input.cif"), atoms)

    params = dict(
        mode=PW(encut),
        xc=xc,
        kpts=kpts_gs,
        occupations=FermiDirac(sigma),
        convergence={'energy': 1e-5, 'density': 1e-4},
        spinpol=spinpol,
        txt=_p(outdir, "gs.txt"),
    )
    if setups is not None:
        params["setups"] = setups
    params.update(gpaw_kwargs)

    calc_gs = GPAW(**params)
    atoms.calc = calc_gs
    epot = atoms.get_potential_energy()      # starts the SCF cycle
    calc_gs.write(_p(outdir, "gs.gpw"))
    return epot


def band(atoms=None, gs=None, path=None, npoints=60, nbands=60, outdir="."):
    """
    Non-self-consistent band structure along `path`; writes bands.json.

    path        special-point string such as 'GXSYGS' (rectangular, the ScXI
                path) or 'GMKG' (hexagonal); None uses ASE's standard path
                of the 2D lattice of the cell
    atoms       only needed for its cell; None takes it from the .gpw file
    gs          ground-state file; None means <outdir>/gs.gpw
    """
    gs = gs or _p(outdir, "gs.gpw")
    calc0 = GPAW(gs, txt=None)
    cell = (atoms if atoms is not None else calc0.atoms).cell
    kpath = cell.bandpath(path, npoints=npoints, pbc=PBC_2D)
    print(f"  band path: {kpath.path}")

    calc_bs = GPAW(gs).fixed_density(
        kpts=kpath,
        symmetry='off',
        nbands=nbands,
        convergence={'energy': 1e-4},
        txt=_p(outdir, "band.txt"),
    )
    calc_bs.get_potential_energy()
    bs = calc_bs.band_structure()
    bs.write(_p(outdir, "bands.json"))
    return bs


def DOS(gs=None, name=None, width=0.05, npts=2000, outdir="."):
    """
    Total DOS and element-resolved (all-electron, atom-projected) PDOS on
    the ground-state k mesh; writes dos.json.

    For a spin-polarised calculation the spin-up and spin-down totals and
    PDOS are stored separately ('total_dos_spin', 'pdos_spin');
    'total_dos' and 'pdos' are then the sums over spin.
    """
    gs = gs or _p(outdir, "gs.gpw")
    calc = GPAW(gs, txt=None)
    fermi_level = calc.get_fermi_level()
    nspins = calc.get_number_of_spins()
    symbols = calc.atoms.get_chemical_symbols()
    elements = list(dict.fromkeys(symbols))

    totals, total_e = [], None
    for s in range(nspins):
        e, w = calc.get_dos(spin=s, npts=npts, width=width)
        totals.append(np.asarray(w))
        total_e = np.asarray(e)

    pdos_spin = {el: [] for el in elements}
    energies_pdos = None
    for el in elements:
        print(f"  -> PDOS of {el}")
        idx = [i for i, sym in enumerate(symbols) if sym == el]
        for s in range(nspins):
            acc = None
            for i in idx:
                e_atom, w_atom = calc.get_all_electron_ldos([i], spin=s, npts=npts, width=width)
                if acc is None:
                    acc = np.zeros_like(w_atom)
                    energies_pdos = np.asarray(e_atom)
                acc += w_atom
            pdos_spin[el].append(acc)

    results = {
        'name': name or calc.atoms.get_chemical_formula(mode="metal", empirical=True),
        'fermi_level': float(fermi_level),
        'nspins': int(nspins),
        'energies': energies_pdos.tolist(),           # grid of the PDOS
        'total_energies': total_e.tolist(),           # grid of the total DOS
        'total_dos': np.sum(totals, axis=0).tolist(),
        'pdos': {el: np.sum(v, axis=0).tolist() for el, v in pdos_spin.items()},
    }
    if nspins == 2:
        results['total_dos_spin'] = [t.tolist() for t in totals]
        results['pdos_spin'] = {el: [a.tolist() for a in v] for el, v in pdos_spin.items()}

    with open(_p(outdir, "dos.json"), 'w') as f:
        json.dump(results, f)
    return results


def band_summary(gs=None, bands_json=None, outdir="."):
    """
    Fermi level, band edges, gap and vacuum level; writes summary.json in the
    format bandfigure.py reads ({"scf": {...}}).

    vbm/cbm come from the band-structure path when bands.json exists (and
    from the SCF k mesh otherwise). The vacuum level is the plane-averaged
    electrostatic potential at the z farthest from the layer.
    """
    gs = gs or _p(outdir, "gs.gpw")
    calc = GPAW(gs, txt=None)
    ef = float(calc.get_fermi_level())
    homo, lumo = calc.get_homo_lumo()
    scf = {"fermi_level": ef, "vbm": float(homo), "cbm": float(lumo),
           "scf_gap": float(max(lumo - homo, 0.0))}

    bands_json = bands_json or _p(outdir, "bands.json")
    if os.path.isfile(bands_json):
        from ase.io.jsonio import read_json
        e = np.asarray(read_json(bands_json).energies)      # (nspin, nk, nbands)
        occ, emp = e[e <= ef], e[e > ef]
        if occ.size and emp.size:
            scf["band_vbm"], scf["band_cbm"] = float(occ.max()), float(emp.min())
            scf["band_gap"] = float(max(emp.min() - occ.max(), 0.0))
            scf["vbm"], scf["cbm"] = scf["band_vbm"], scf["band_cbm"]

    try:
        v = calc.get_electrostatic_potential()             # (nx, ny, nz), eV
        vz = v.mean(axis=(0, 1))
        atoms = calc.atoms
        z = atoms.positions[:, 2] % atoms.cell[2, 2]
        z_mid = (z.max() + z.min()) / 2 + atoms.cell[2, 2] / 2   # opposite the layer
        iz = int(round(z_mid / atoms.cell[2, 2] * len(vz))) % len(vz)
        scf["vacuum_level"] = float(vz[iz])
        scf["work_function"] = scf["vacuum_level"] - ef
    except Exception as err:                                 # not available in every mode
        print(f"  vacuum level not computed: {err}")

    summary = {"scf": scf}
    with open(_p(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("  " + ", ".join(f"{k} = {v:.3f}" for k, v in scf.items()))
    return summary


def optical(gs_file=None, kpts_opt=(16, 16, 1), nbands=120, outdir="."):
    """
    Dense-k, many-band calculator for gpaw.response (dielectric function,
    absorption); writes optics_ready.gpw.
    """
    gs_file = gs_file or _p(outdir, "gs.gpw")
    calc_diag = GPAW(gs_file).fixed_density(
        kpts=kpts_opt,
        nbands=nbands,
        symmetry='off',
        txt=_p(outdir, "optics_diag.txt"),
    )
    calc_diag.get_potential_energy()
    calc_diag.diagonalize_full_hamiltonian(nbands=nbands)
    out = _p(outdir, "optics_ready.gpw")
    calc_diag.write(out, mode='all')
    return out
