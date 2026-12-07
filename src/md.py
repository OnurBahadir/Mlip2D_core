"""
NVT (Langevin) molecular dynamics of a 2D layer, e.g. for a thermal
stability check.

Usage:
    import md
    md.md(ScSI, calc, name="ScSI", T_sim=300)                # 5x4x1 for ScSI
    md.md(MoS2, calc, name="MoS2", T_sim=300, supercell=(6, 6, 1))

Writes <name>_<T>K.traj (frames every loginterval steps) and <name>_<T>K.txt
(ASE MDLogger: Time[ps], Etot, Epot, Ekin, T[K]), which figure.plot_md_temperature
reads. Use traj2cif.traj_to_cif to pull snapshots out of the trajectory.
"""
import os

import numpy as np
from ase import units
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from relax import auto_supercell, default_name

MIN_LENGTH = 19.0      # A; auto supercell (gives 5x4x1 for ScSI, a ~ 3.9 A, b ~ 5.2 A)


def md(atoms, calc, name=None, T_sim=300, timestep=1.0, steps=7000,
       friction=0.01, loginterval=10, supercell=None, print_interval=200,
       seed=None, outdir="."):
    """
    Langevin NVT run of a supercell of `atoms` at T_sim (K).

    atoms           relaxed unit cell
    calc            ASE calculator
    name            output prefix (keep the material in it, or runs at the same
                    temperature overwrite each other); None uses the formula
    timestep        fs
    steps           number of MD steps
    friction        Langevin friction, 1/fs
    loginterval     write a frame / log line every loginterval steps
    supercell       (n1, n2, 1); None picks the smallest one with both in-plane
                    lengths >= MIN_LENGTH
    seed            random seed for the initial velocities and the noise

    Returns the final supercell.
    """
    name = name or default_name(atoms)
    supercell = tuple(supercell) if supercell is not None else auto_supercell(atoms, MIN_LENGTH)
    work = atoms.repeat(supercell)
    work.calc = calc
    rng = np.random.default_rng(seed)

    # start at 2T: about half of the kinetic energy flows into the potential energy
    MaxwellBoltzmannDistribution(work, temperature_K=2 * T_sim, rng=rng)
    Stationary(work)

    os.makedirs(outdir, exist_ok=True)
    prefix = os.path.join(outdir, f"{name}_{T_sim:g}K")
    if os.path.exists(f"{prefix}.txt"):     # ASE appends to a log; the .traj is overwritten
        os.remove(f"{prefix}.txt")
    dyn = Langevin(work,
                   timestep=timestep * units.fs,
                   temperature_K=T_sim,
                   friction=friction / units.fs,
                   trajectory=f"{prefix}.traj",
                   logfile=f"{prefix}.txt",
                   loginterval=loginterval,
                   rng=rng)

    print(f"  MD {name}: {len(work)} atoms ({supercell[0]}x{supercell[1]}x{supercell[2]}), "
          f"T = {T_sim} K, {steps} steps of {timestep} fs")

    def print_status():
        n = len(work)
        epot = work.get_potential_energy()
        ekin = work.get_kinetic_energy()
        print(f"  step {dyn.nsteps:6d} | T {work.get_temperature():7.1f} K | "
              f"Epot {epot / n:9.4f} eV/atom | Etot {epot + ekin:12.4f} eV")

    dyn.attach(print_status, interval=print_interval)
    dyn.run(steps)
    return work
