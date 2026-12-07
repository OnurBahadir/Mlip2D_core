"""
Electronic band + DOS figures from the files band.py writes (nothing is
recomputed). One result folder per system:

    <result_dir>/bands.json     ASE BandStructure (absolute energies)
    <result_dir>/dos.json       total DOS and element PDOS
    <result_dir>/summary.json   E_F, VBM/CBM, vacuum level, gap  (optional)
    <result_dir>/input.cif      structure, for the atom count     (optional)

Figures:
    plot_band_dos(dir)                  band structure + DOS/PDOS of one system;
                                        spin-polarised: up solid, down dashed,
                                        DOS down to the left (negative)
    plot_dos_compare(dir, ref_dir)      two systems' DOS aligned at the vacuum
                                        level, zero = VBM of the reference
                                        (e.g. doped vs pristine, or two layers)
    plot_band_compare(dir, ref_dir)     bands of two systems on one axis, same
                                        alignment (same path, e.g. same supercell)

Usage:
    import bandfigure
    bandfigure.plot_band_dos("band/ScSI")
    bandfigure.plot_band_dos("band/MoS2", ylim=(-3, 3))
    bandfigure.plot_dos_compare("band/Nb_ScSI", "band/ScSI_2x2",
                                labels=("Nb:ScSI", "ScSI"), highlight=("Nb", "d"))

or from the shell:
    python src/bandfigure.py band/ScSI band/MoS2 --outdir figures/band
"""
import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from figure import (DOWN_COLOR, MAIN_COLOR, REF_COLOR, ZERO_COLOR,  # noqa: E402
                    element_colors, load_bands, nice_ceil, set_style)

FORMATS = ("png", "tiff", "pdf")
DPI = 600
DOS_MARGIN = 1.25               # DOS axis: highest peak in range x DOS_MARGIN, rounded
LEGEND_FONTSIZE = 5             # pt, bold

ENERGY_LABEL = {
    "fermi": r"$E - E_\mathrm{F}$ (eV)",
    "vbm": r"$E - E_\mathrm{VBM}$ (eV)",
    "vacuum": r"$E - E_\mathrm{vac}$ (eV)",
}


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------
def has_results(result_dir, files=("bands.json", "dos.json")):
    return all(os.path.isfile(os.path.join(result_dir, f)) for f in files)


def load_json(result_dir, fname, default=None):
    path = os.path.join(result_dir, fname)
    if not os.path.isfile(path):
        if default is not None:
            return default
        raise FileNotFoundError(path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def system_name(result_dir, dos=None):
    return (dos or {}).get("name") or os.path.basename(os.path.normpath(result_dir))


def n_atoms(result_dir):
    from ase.io import read
    return len(read(os.path.join(result_dir, "input.cif")))


def scf_info(result_dir, dos):
    """summary.json['scf'] if present, else just the Fermi level from dos.json."""
    scf = load_json(result_dir, "summary.json", default={}).get("scf", {})
    scf.setdefault("fermi_level", dos["fermi_level"])
    return scf


def choose_reference(scf, dos, kind="auto"):
    """'auto': VBM for a non-magnetic semiconductor (gap > 0.05 eV), else E_F."""
    if kind == "auto":
        gap = scf.get("band_gap", scf.get("scf_gap", 0.0))
        kind = "vbm" if ("vbm" in scf and gap > 0.05 and dos.get("nspins", 1) == 1) else "fermi"
    key = {"fermi": "fermi_level", "vbm": "vbm", "vacuum": "vacuum_level"}[kind]
    if key not in scf:
        raise KeyError(f"'{key}' is not in summary.json (run band.band_summary)")
    return kind, scf[key]


def aligned_offset(result_dir, ref_dir):
    """Vacuum alignment: E_aligned = E - offset, zero = VBM of the reference.
    offset = E_vac(system) - E_vac(ref) + VBM(ref)."""
    s = load_json(result_dir, "summary.json")["scf"]
    r = load_json(ref_dir, "summary.json")["scf"]
    return s["vacuum_level"] - r["vacuum_level"] + r["vbm"]


def _on_grid(dos, values, key_grid):
    """Put a curve onto the PDOS energy grid if it was stored on another one."""
    e = np.asarray(dos["energies"])
    values = np.asarray(values)
    if len(values) == len(e):
        return values
    if key_grid in dos and len(dos[key_grid]) == len(values):
        return np.interp(e, np.asarray(dos[key_grid]), values, left=0, right=0)
    raise ValueError("DOS curve and energy grid have different lengths")


def total_curves(dos):
    """Total DOS per spin, on the PDOS grid (non-magnetic: one curve)."""
    if dos.get("nspins", 1) == 2 and dos.get("total_dos_spin"):
        return [_on_grid(dos, t, "total_energies") for t in dos["total_dos_spin"]]
    try:
        return [_on_grid(dos, dos["total_dos"], "total_energies")]
    except ValueError:                       # old files: rebuild from the PDOS
        return [np.sum([np.asarray(v) for v in dos["pdos"].values()], axis=0)]


def pdos_curves(dos, colors=None, mode="element", channels=None):
    """
    [(label, colour, [PDOS per spin])].

    Reads band.py's 'pdos' / 'pdos_spin' (element-resolved) and, if present,
    'pdos_l' ({element: {l: [per spin]}}, orbital-resolved). mode="orbital"
    draws channels[element] (e.g. {"Sc": "d", "S": "p"}) from 'pdos_l'.
    """
    nsp = dos.get("nspins", 1)
    if "pdos_l" in dos:
        elements = list(dos["pdos_l"])
    else:
        elements = list(dos.get("pdos", {}))
    cmap = element_colors(elements, colors)
    curves = []
    for el in elements:
        if "pdos_l" in dos:
            chans = dos["pdos_l"][el]
            if mode == "orbital":
                lab = (channels or {}).get(el)
                if lab in chans:
                    curves.append((f"{el}-{lab}", cmap[el], [np.asarray(a) for a in chans[lab]]))
                continue
            n = len(next(iter(chans.values())))
            curves.append((el, cmap[el], [np.sum([np.asarray(chans[l][s]) for l in chans], axis=0)
                                          for s in range(n)]))
        elif nsp == 2 and "pdos_spin" in dos:
            curves.append((el, cmap[el], [np.asarray(a) for a in dos["pdos_spin"][el]]))
        else:
            curves.append((el, cmap[el], [np.asarray(dos["pdos"][el])]))
    return curves


# ----------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------
def draw_bands(ax, x, E, ref, colors=(MAIN_COLOR, DOWN_COLOR), styles=("-", "--"), lw=0.8,
               alpha=1.0, zorder=3):
    for s in range(E.shape[0]):
        for b in range(E.shape[2]):
            ax.plot(x, E[s, :, b] - ref, color=colors[s], ls=styles[s], lw=lw, alpha=alpha,
                    zorder=zorder)


def style_band_axes(ax, X, labels, ylim, ylabel):
    for t in X:
        ax.axvline(t, color="black", lw=0.4, alpha=0.2, zorder=1)
    ax.set_xlim(X[0], X[-1])
    ax.set_ylim(ylim)
    ax.set_xticks(X)
    ax.set_xticklabels(labels, fontweight="bold", fontsize=6)
    ax.set_ylabel(ylabel, fontweight="bold", fontsize=8)
    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="x", which="major", bottom=True, top=False, length=2.0, width=0.5,
                   direction="in")
    ax.tick_params(axis="y", which="major", left=True, right=False, length=2.0, width=0.5,
                   direction="in")
    for lab in ax.get_yticklabels():
        lab.set_fontweight("bold")


def draw_dos_panel(ax, e, totals, curves, ylim):
    """Vertical DOS panel; spin down on the negative side. PDOS first, then total."""
    nsp = len(totals)
    signs = [1, -1] if nsp == 2 else [1]
    for lab, color, arrs in curves:
        for s, a in enumerate(arrs[:nsp]):
            ax.plot(signs[s] * a, e, color=color, lw=0.7, zorder=3, label=lab if s == 0 else None)
    for s, t in enumerate(totals):
        ax.plot(signs[s] * t, e, color=MAIN_COLOR, lw=0.75, zorder=4,
                label="Total" if s == 0 else None)
        ax.fill_betweenx(e, 0, signs[s] * t, color=MAIN_COLOR, alpha=0.12, lw=0, zorder=2)

    mask = (e >= ylim[0]) & (e <= ylim[1])
    peak = max(float(t[mask].max()) for t in totals) if mask.any() else 1.0
    xmax = nice_ceil(peak * DOS_MARGIN)
    ax.set_xlim(-xmax if nsp == 2 else 0.0, xmax)
    ax.axhline(0, color=ZERO_COLOR, ls="--", lw=0.6, alpha=0.8, zorder=1)
    if nsp == 2:
        ax.axvline(0, color="black", lw=0.4, alpha=0.4, zorder=1)
        ax.text(0.97, 0.02, "↑", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                fontweight="bold")
        ax.text(0.03, 0.02, "↓", transform=ax.transAxes, ha="left", va="bottom", fontsize=6,
                fontweight="bold")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))

    ax.set_xlabel("DOS", fontweight="bold", fontsize=8)
    ax.tick_params(axis="both", which="both", length=0)
    ax.tick_params(axis="x", which="major", bottom=True, top=False, length=2.0, width=0.5,
                   direction="in")
    ax.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)
    for lab in ax.get_xticklabels():
        lab.set_fontweight("bold")
        lab.set_fontsize(6)


def legend(fig, ax, handles=None, labels=None, loc="inside"):
    """Small bold legend. loc: 'inside' (upper right), 'right' (outside), 'top'."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    common = dict(frameon=False, prop={"size": LEGEND_FONTSIZE, "weight": "bold"},
                  handlelength=0.9, handletextpad=0.3)
    if loc == "inside":
        ax.legend(handles, labels, loc="upper right", labelspacing=0.25, borderaxespad=0.2,
                  **common)
    elif loc == "right":
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  borderaxespad=0.0, **common)
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                   ncol=len(labels), columnspacing=1.0, borderaxespad=0.0, **common)


def save(fig, name, outdir, formats=FORMATS, dpi=DPI):
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, name)
    with warnings.catch_warnings():       # top legends: harmless tight_layout warning
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout(pad=0.5)
    for ext in formats:
        fig.savefig(f"{base}.{ext}", dpi=dpi, bbox_inches="tight", format=ext)
    plt.close(fig)
    print(f"  saved {base}.({'/'.join(formats)})")


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def plot_band_dos(result_dir, name=None, reference="auto", ylim=(-3.0, 4.0),
                  outdir="figures/band", colors=None, pdos_mode="element",
                  pdos_channels=None, annotate_gap=True, legend_loc="inside",
                  formats=FORMATS):
    """
    One system: band structure (left) + DOS/PDOS (right).

    reference       'auto', 'fermi', 'vbm' or 'vacuum' (energy zero)
    colors          {element: colour} overrides
    pdos_mode       'element' or 'orbital' (needs 'pdos_l' and pdos_channels)
    """
    set_style()
    E, x, X, labels, _ = load_bands(os.path.join(result_dir, "bands.json"))
    dos = load_json(result_dir, "dos.json")
    scf = scf_info(result_dir, dos)
    kind, ref = choose_reference(scf, dos, reference)
    name = name or system_name(result_dir, dos)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.625), dpi=150, sharey=True,
                                   gridspec_kw={"width_ratios": [3, 1], "wspace": 0.05})
    draw_bands(ax1, x, E, ref)
    ax1.axhline(0, color=ZERO_COLOR, ls="--", lw=0.6, alpha=0.8, zorder=2)
    style_band_axes(ax1, X, labels, ylim, ENERGY_LABEL[kind])

    draw_dos_panel(ax2, np.asarray(dos["energies"]) - ref, total_curves(dos),
                   pdos_curves(dos, colors, pdos_mode, pdos_channels), ylim)
    legend(fig, ax2, loc=legend_loc)

    if E.shape[0] == 2:   # spin legend on the band panel
        ax1.legend([Line2D([], [], color=MAIN_COLOR, lw=0.8),
                    Line2D([], [], color=DOWN_COLOR, lw=0.8, ls="--")],
                   ["↑", "↓"], loc="upper right", frameon=False, handlelength=1.2,
                   prop={"size": LEGEND_FONTSIZE, "weight": "bold"})
    elif annotate_gap and "vbm" in scf and "cbm" in scf:
        gap = scf.get("band_gap", scf.get("scf_gap"))
        if gap and gap > 0.05:
            y_mid = 0.5 * (scf["vbm"] + scf["cbm"]) - ref
            ax1.text(0.5 * (X[0] + X[-1]), y_mid, rf"$E_g$ = {gap:.2f} eV", ha="center",
                     va="center", fontsize=6, fontweight="bold")
    save(fig, f"{name}_band_dos", outdir, formats)


def plot_dos_compare(result_dir, ref_dir, labels=None, highlight=None, xlim=(-3.0, 4.0),
                     outdir="figures/band", name="dos_compare", formats=FORMATS):
    """
    DOS of a system and of a reference aligned at the vacuum level (zero =
    reference VBM). The reference DOS is scaled by the atom-count ratio (so a
    unit-cell reference matches a supercell). Needs summary.json with
    vacuum_level and vbm for both (band.band_summary).

    labels          (system label, reference label)
    highlight       element or (element, orbital) of the system to fill in,
                    e.g. "Nb" or ("Nb", "d") for a dopant
    """
    set_style()
    dd, dp = load_json(result_dir, "dos.json"), load_json(ref_dir, "dos.json")
    labels = labels or (system_name(result_dir, dd), system_name(ref_dir, dp))
    sp = load_json(ref_dir, "summary.json")["scf"]
    sd = load_json(result_dir, "summary.json")["scf"]
    e_d = np.asarray(dd["energies"]) - aligned_offset(result_dir, ref_dir)
    e_p = np.asarray(dp["energies"]) - aligned_offset(ref_dir, ref_dir)
    try:
        scale = n_atoms(result_dir) / n_atoms(ref_dir)
    except Exception:
        scale = 1.0
    tp = np.sum(total_curves(dp), axis=0) * scale
    td = total_curves(dd)
    nsp = len(td)

    hl, hl_label, hl_color = None, None, None
    if highlight:
        el, orb = (highlight, None) if isinstance(highlight, str) else highlight
        for lab, color, arrs in pdos_curves(dd):
            if lab == el:
                hl, hl_label, hl_color = arrs, el, color
        if orb and "pdos_l" in dd and orb in dd["pdos_l"].get(el, {}):
            hl, hl_label = [np.asarray(a) for a in dd["pdos_l"][el][orb]], f"{el}-{orb}"
        if hl is None:
            print(f"  highlight {highlight}: no such PDOS in {result_dir}")

    fig, ax = plt.subplots(figsize=(3.5, 2.0), dpi=150)
    p_label = labels[1] if scale == 1 else f"{labels[1]} (×{scale:g})"
    signs = (1, -1) if nsp == 2 else (1,)
    for s, sg in enumerate(signs):
        ax.fill_between(e_p, 0, sg * tp / nsp, color=REF_COLOR, alpha=0.35, lw=0, zorder=2,
                        label=p_label if s == 0 else None)
        ax.plot(e_d, sg * td[s], color=MAIN_COLOR, lw=0.75, zorder=4,
                label=labels[0] if s == 0 else None)
        if hl is not None and s < len(hl):
            ax.fill_between(e_d, 0, sg * hl[s], color=hl_color, alpha=0.6, lw=0, zorder=5,
                            label=hl_label if s == 0 else None)
    if nsp == 2:
        ax.axhline(0, color="black", lw=0.4, alpha=0.4, zorder=1)
        ax.text(0.99, 0.97, "↑", transform=ax.transAxes, ha="right", va="top", fontsize=6,
                fontweight="bold")
        ax.text(0.99, 0.03, "↓", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                fontweight="bold")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))

    # reference band edges and the Fermi level of the system
    ax.axvline(0.0, color=REF_COLOR, ls="--", lw=0.6, zorder=1)
    ax.axvline(sp["cbm"] - sp["vbm"], color=REF_COLOR, ls="--", lw=0.6, zorder=1)
    ax.axvline(sd["fermi_level"] - aligned_offset(result_dir, ref_dir), color=MAIN_COLOR,
               ls=":", lw=0.8, zorder=1)

    mask_d = (e_d >= xlim[0]) & (e_d <= xlim[1])
    mask_p = (e_p >= xlim[0]) & (e_p <= xlim[1])
    peak = max([float(t[mask_d].max()) for t in td] + [float((tp / nsp)[mask_p].max())])
    ymax = nice_ceil(peak * 1.1)
    ax.set_xlim(xlim)
    ax.set_ylim(-ymax if nsp == 2 else 0.0, ymax)
    ax.set_xlabel(rf"$E - E_\mathrm{{VBM}}^\mathrm{{{labels[1]}}}$ (eV)", fontweight="bold",
                  fontsize=8)
    ax.set_ylabel("DOS", fontweight="bold", fontsize=8)
    ax.tick_params(axis="both", which="both", direction="in", length=2.0, width=0.5,
                   top=False, right=False)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontweight("bold")
        lab.set_fontsize(6)
    legend(fig, ax, loc="top")
    save(fig, name, outdir, formats)


def plot_band_compare(result_dir, ref_dir, labels=None, ylim=(-3.0, 4.0),
                      outdir="figures/band", name="band_compare", formats=FORMATS):
    """
    Bands of a system (blue) over a reference (grey dashed), vacuum aligned
    (zero = reference VBM). Both must use the same path; small lattice
    differences are absorbed by mapping the reference k axis onto the system's
    segments.
    """
    set_style()
    Ed, xd, Xd, klabels, _ = load_bands(os.path.join(result_dir, "bands.json"))
    Ep, xp, Xp, ref_klabels, _ = load_bands(os.path.join(ref_dir, "bands.json"))
    if len(Xp) != len(Xd) or ref_klabels != klabels:
        raise ValueError(f"different band paths ({'-'.join(klabels)} vs "
                         f"{'-'.join(ref_klabels)}); band_compare needs the same path")
    labels = labels or (system_name(result_dir), system_name(ref_dir))
    sd = load_json(result_dir, "summary.json")["scf"]
    off_d = aligned_offset(result_dir, ref_dir)
    off_p = aligned_offset(ref_dir, ref_dir)

    fig, ax = plt.subplots(figsize=(3.5, 2.625), dpi=150)
    draw_bands(ax, np.interp(xp, Xp, Xd), Ep, off_p, colors=(REF_COLOR, REF_COLOR),
               styles=("--", "--"), lw=0.5, alpha=0.8, zorder=2)
    draw_bands(ax, xd, Ed, off_d, lw=0.7)
    ax.axhline(0, color=ZERO_COLOR, ls="--", lw=0.6, alpha=0.8, zorder=1)
    ax.axhline(sd["fermi_level"] - off_d, color=MAIN_COLOR, ls=":", lw=0.8, zorder=1)
    style_band_axes(ax, Xd, klabels, ylim,
                    rf"$E - E_\mathrm{{VBM}}^\mathrm{{{labels[1]}}}$ (eV)")

    handles = [Line2D([], [], color=REF_COLOR, lw=0.6, ls="--"),
               Line2D([], [], color=MAIN_COLOR, lw=0.8)]
    labs = [labels[1], f"{labels[0]} ↑" if Ed.shape[0] == 2 else labels[0]]
    if Ed.shape[0] == 2:
        handles.append(Line2D([], [], color=DOWN_COLOR, lw=0.8, ls="--"))
        labs.append(f"{labels[0]} ↓")
    legend(fig, ax, handles, labs, loc="top")
    save(fig, name, outdir, formats)


# ----------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Band + DOS figures from band.py results.")
    ap.add_argument("dirs", nargs="+", help="result folders (bands.json, dos.json, ...)")
    ap.add_argument("--outdir", default="figures/band")
    ap.add_argument("--ylim", nargs=2, type=float, default=(-3.0, 4.0))
    ap.add_argument("--reference", default="auto", choices=("auto", "fermi", "vbm", "vacuum"))
    ap.add_argument("--compare", metavar="REF_DIR",
                    help="also compare every folder with this reference (needs summary.json)")
    args = ap.parse_args()

    for d in args.dirs:
        if has_results(d):
            plot_band_dos(d, reference=args.reference, ylim=tuple(args.ylim), outdir=args.outdir)
        else:
            print(f"[{d}] skipped: bands.json / dos.json missing")
        if args.compare and has_results(d) and os.path.normpath(d) != os.path.normpath(args.compare):
            try:
                tag = system_name(d)
                plot_dos_compare(d, args.compare, outdir=args.outdir, name=f"{tag}_dos_compare")
                plot_band_compare(d, args.compare, ylim=tuple(args.ylim), outdir=args.outdir,
                                  name=f"{tag}_band_compare")
            except (KeyError, FileNotFoundError, ValueError) as err:
                print(f"[{d}] comparison skipped (vacuum level / VBM missing): {err}")
