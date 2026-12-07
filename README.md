# mlip2d_core

Python scripts for 2D monolayers with machine-learning interatomic potentials
(MACE or any ASE calculator) and GPAW: relaxation, phonons, molecular dynamics
and electronic structure, with publication-style figures.

The scripts were written for the ScXI (X = S, Se, Te) monolayers and are kept
general: every function takes an ASE `Atoms` object and a calculator, so the
same calls work for any 2D material, rectangular (ScSI, phosphorene, GeSe, ...)
or hexagonal (graphene, MoS2, h-BN, ...).

## Quick start

`main.py` runs the whole workflow for one material, with every parameter
written out and commented:

1. structure (ase.build, a CIF file, or fractional coordinates)
2. calculator (MACE)
3. relaxation
4. phonons + figures
5. electronic structure with GPAW + figures
6. molecular dynamics + snapshots + figures

Edit it (material, parameters, which steps to run) and run:

```bash
python main.py
```

On Kaggle (or Colab), open `kaggle_workflow.ipynb`: the same steps as separate
parts - libraries (incl. GPAW), structure, calculator, relaxation, phonons, MD,
bands - with every parameter written out and the figures shown inline.

The same calls from your own script:

```python
import sys; sys.path.insert(0, "src")
from ase.build import graphene
from mace.calculators import mace_mp
import relax, phonon, md, figure

calc = mace_mp(model="medium-omat-0", dispersion=True, default_dtype="float64")
g = graphene(a=2.46, vacuum=10); g.pbc = True

G = relax.relax(g, calc, name="graphene")
ph = phonon.calculate_phonon(G, calc, N_supercell=6)     # path G-M-K-G found automatically
figure.plot_phonon_dos(ph, filepath="graphene_phonon_dos")
md.md(G, calc, name="graphene", T_sim=300)
```

## Installation

```bash
git clone https://github.com/<user>/mlip2d_core.git
cd mlip2d_core
pip install -r requirements.txt
```

The modules are plain files in `src/`; add that folder to the path
(`sys.path.insert(0, "path/to/mlip2d_core/src")`, as `main.py` does). GPAW
(`band.py`) is only needed for the electronic structure and is easiest to
install on Linux or Colab (`conda install -c conda-forge gpaw`).

## Layout

```
mlip2d_core/
  main.py              full workflow with all parameters (start here)
  kaggle_workflow.ipynb  the same workflow as a Kaggle notebook, one part per step
  src/                 the modules below
  examples/workflow.py the same steps looped over two materials (ScTeI, MoS2)
  requirements.txt
```

## Modules

| file | what it does | main functions |
|---|---|---|
| `relax.py` | structure helpers and two-stage relaxation (FIRE, then LBFGS + in-plane cell) | `relax`, `build_2d`, `to_rectangular`, `lattice_2d`, `auto_supercell` |
| `phonon.py` | harmonic phonons with phonopy | `calculate_phonon`, `save_phonon`, `element_pdos` |
| `md.py` | Langevin NVT MD (thermal stability) | `md` |
| `traj2cif.py` | snapshots of an MD trajectory as CIF | `traj_to_cif` |
| `band.py` | GPAW ground state (PBE / PBE+U), bands, DOS/PDOS, band edges, vacuum level, optics | `groundState`, `band`, `DOS`, `band_summary`, `optical` |
| `figure.py` | MD energy/temperature, phonon and electronic band + DOS, optics plots | `plot_md_temperature`, `plot_phonon`, `plot_phonon_dos`, `plot_band`, `plot_band_and_dos`, `plot_photoelectric_properties` |
| `bandfigure.py` | band + DOS figures from `band.py` result folders; comparison of two systems (e.g. doped vs pristine) | `plot_band_dos`, `plot_dos_compare`, `plot_band_compare`; CLI |
| `phononfigure.py` | phonon figures from `phonon.save_phonon` files; comparison of two systems | `plot_band_dos`, `plot_band_compare`, `plot_formation_vib`; CLI |

## Conventions

* The layer lies in the xy plane; the vacuum is along z (the third cell vector).
  Periodic boundary conditions stay on in all directions for the MLIP.
* Band and phonon paths default to the standard path of the 2D Bravais lattice
  (rectangular: G-X-S-Y-G-S, hexagonal: G-M-K-G, ...); pass `path=` to override.
* The MD supercell defaults to the smallest one with both in-plane lengths
  >= 19 A (5x4x1 for ScSI, 8x8x1 for graphene); pass `supercell=` to override.
* Element colours in the figures: the ScXI colours for Sc, S/Se/Te, I, Nb and a
  fallback palette for any other element; override with `colors=` /
  `element_colors_override=`.

## Figures from saved results

```bash
python src/bandfigure.py results/band/graphene results/band/MoS2 --outdir figures/band
python src/phononfigure.py results/phonon graphene MoS2 --outdir figures/phonon
```
