"""
Snapshots at chosen times of an MD trajectory, written as CIF files.

Usage:
    import traj2cif
    traj2cif.traj_to_cif("ScSI_900K.traj", times_ps=[1, 2, 3, 4],
                         timestep_fs=1.0, loginterval=10)
"""
import os

from ase.io import read, write


def traj_to_cif(traj_file, times_ps, timestep_fs=1.0, loginterval=10,
                prefix=None, outdir="."):
    """
    traj_file       trajectory written by md.md() (or any ASE trajectory)
    times_ps        times (ps) of the frames to write
    timestep_fs     MD timestep used for the run
    loginterval     steps between frames (the md() argument of the same name)
    prefix          file prefix; None uses the trajectory name, e.g.
                    ScSI_900K -> ScSI_900K_1ps.cif

    Returns the list of written files.
    """
    frames = read(traj_file, index=":")
    print(f"  {traj_file}: {len(frames)} frames")
    prefix = prefix or os.path.splitext(os.path.basename(traj_file))[0]
    os.makedirs(outdir, exist_ok=True)

    written = []
    for t in times_ps:
        i = int(round(t * 1000 / (timestep_fs * loginterval)))
        if i >= len(frames):
            print(f"  t = {t:g} ps is past the end of the run; using the last frame")
            i = len(frames) - 1
        atoms = frames[i].copy()
        atoms.wrap()                       # bring the atoms back into the cell
        path = os.path.join(outdir, f"{prefix}_{t:g}ps.cif")
        write(path, atoms)
        written.append(path)
        print(f"  t = {t:g} ps -> frame {i} -> {path}")
    return written
