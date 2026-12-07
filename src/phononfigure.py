"""
Phonon figures from the files phonon.save_phonon writes (nothing is
recomputed):

    <results_dir>/<name>_band.yaml          phonopy band structure (with labels)
    <results_dir>/<name>_total_dos.dat      frequency, total DOS
    <results_dir>/<name>_element_pdos.dat   frequency, one column per element

Figures:
    plot_band_dos(results_dir, name)                band structure + DOS / element PDOS
    plot_band_compare(results_dir, name, ref_name)  bands of two systems on one axis
                                                    (system blue, reference grey
                                                    dashed) + both total DOS and,
                                                    optionally, one element's PDOS
    plot_formation_vib(path)                        vibrational free energy table
                                                    (T, dF_vib, E_f) as two panels

Usage:
    import phonon, phononfigure
    ph = phonon.calculate_phonon(ScSI, calc, N_supercell=4)
    phonon.save_phonon(ph, "ScSI", outdir="phonon_results")
    phononfigure.plot_band_dos("phonon_results", "ScSI")

or from the shell (several names get a common frequency axis):
    python src/phononfigure.py phonon_results ScSI ScSeI ScTeI --outdir figures/phonon
"""
import argparse
import os
import warnings
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from figure import (MAIN_COLOR, REF_COLOR, ZERO_COLOR, element_colors,  # noqa: E402
                    pretty_label, set_style)

FORMATS = ("png", "tiff", "pdf")
DPI = 600
IMAG_TOL = 0.1           # THz, same threshold as phonon.py
LEGEND_FONTSIZE = 5      # pt, bold
DOS_MARGIN = 1.25        # PhDOS axis: highest peak x DOS_MARGIN ...
DOS_ROUND = 10           # ... rounded up to the next multiple of DOS_ROUND


# ----------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------
def rpath(results_dir, name, suffix):
    return os.path.join(results_dir, f"{name}_{suffix}")


def has_results(results_dir, name):
    return all(os.path.isfile(rpath(results_dir, name, s))
               for s in ("band.yaml", "total_dos.dat", "element_pdos.dat"))


@lru_cache(maxsize=None)
def read_band_yaml(path):
    """
    phonopy band.yaml -> (segment distances, segment frequencies [nq, nbranch],
    tick labels or None). A break in the path gives a label such as 'K|M'.
    """
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)   # fast reader if libyaml exists
    with open(path, encoding="utf-8") as f:
        data = yaml.load(f, Loader=loader)
    dist = np.array([p["distance"] for p in data["phonon"]])
    freq = np.array([[b["frequency"] for b in p["band"]] for p in data["phonon"]])
    edges = np.cumsum([0, *data["segment_nqpoint"]])
    segs = list(zip(edges[:-1], edges[1:]))

    labels = None
    if data.get("labels"):
        pairs = [[pretty_label(a), pretty_label(b)] for a, b in data["labels"]]
        labels = [pairs[0][0]]
        for i, (_, end) in enumerate(pairs):
            nxt = pairs[i + 1][0] if i + 1 < len(pairs) else end
            labels.append(end if nxt == end else f"{end}|{nxt}")
    return [dist[a:b] for a, b in segs], [freq[a:b] for a, b in segs], labels


def read_total_dos(path):
    data = np.loadtxt(path)
    return data[:, 0], data[:, 1]


def read_element_pdos(path):
    """element_pdos.dat (header '# freq(THz) Sc S I') -> (frequencies, {element: PDOS})."""
    with open(path, encoding="utf-8") as f:
        names = f.readline().lstrip("#").split()[1:]
    data = np.loadtxt(path, ndmin=2)
    return data[:, 0], {el: data[:, i + 1] for i, el in enumerate(names)}


# ----------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------
def tick_positions(segs_d):
    return [segs_d[0][0]] + [seg[-1] for seg in segs_d]


def rescale_to(segs_d, ref_d):
    """Map the segments of one path onto the segment lengths of another, so the
    bands of two structures with slightly different lattices share one x axis."""
    out = []
    for q, r in zip(segs_d, ref_d):
        span = q[-1] - q[0]
        out.append(r[0] + (q - q[0]) * (r[-1] - r[0]) / span if span > 0 else np.full_like(q, r[0]))
    return out


def draw_bands(ax, segs_d, segs_f, color, aura=True, **kwargs):
    """Thin main line + optional soft glow (aura), as in figure.py."""
    style = {"lw": 0.75, "zorder": 3, **kwargs}
    for q, f in zip(segs_d, segs_f):
        for band in f.T:
            if aura:
                ax.plot(q, band, color=color, lw=2.5, alpha=0.05, zorder=2)
                ax.plot(q, band, color=color, lw=1.2, alpha=0.15, zorder=2)
            ax.plot(q, band, color=color, **style)


def freq_limits(*band_sets):
    """Common y range. Imaginary modes (< -IMAG_TOL THz) are shown; numerical
    noise near Γ (> -IMAG_TOL) keeps 0 as the lower limit."""
    fmin = min(np.min(f) for segs in band_sets for f in segs)
    fmax = max(np.max(f) for segs in band_sets for f in segs)
    lower = 1.1 * fmin if fmin < -IMAG_TOL else 0.0
    return lower, 1.05 * fmax


def style_band_dos_axes(ax1, ax2, ticks, labels, ylim, xlim_dos):
    for t in ticks:
        ax1.axvline(t, color="black", lw=0.4, alpha=0.2, zorder=1)
    for ax in (ax1, ax2):
        ax.axhline(0, color=ZERO_COLOR, lw=0.5, alpha=0.5, zorder=1)
        ax.tick_params(axis="both", which="both", length=0)
        ax.tick_params(axis="x", which="major", bottom=True, top=False, length=2.0, width=0.5,
                       direction="in")

    ax1.set_xlim(ticks[0], ticks[-1])
    ax1.set_ylim(ylim)
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels or [""] * len(ticks), fontweight="bold", fontsize=6)
    ax1.set_ylabel("Frequency (THz)", fontweight="bold", fontsize=8)
    ax1.tick_params(axis="y", which="major", left=True, right=False, length=2.0, width=0.5,
                    direction="in", labelleft=True)
    for label in ax1.get_yticklabels():
        label.set_fontweight("bold")

    ax2.set_xlim(xlim_dos)
    ax2.set_xlabel("PhDOS", fontweight="bold", fontsize=8)
    ax2.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)
    for label in ax2.get_xticklabels():
        label.set_fontweight("bold")
        label.set_fontsize(6)


def band_dos_figure():
    return plt.subplots(1, 2, figsize=(3.5, 2.625), dpi=150, sharey=True,
                        gridspec_kw={"width_ratios": [3, 1], "wspace": 0.05})


def dos_legend(fig, ax, loc="inside"):
    """Small bold DOS legend: 'inside' (upper right), 'right' (outside), 'top'."""
    handles, labels = ax.get_legend_handles_labels()
    common = dict(frameon=False, prop={"size": LEGEND_FONTSIZE, "weight": "bold"},
                  handlelength=0.8, handletextpad=0.3)
    if loc == "inside":
        ax.legend(handles, labels, loc="upper right", labelspacing=0.25, borderaxespad=0.2,
                  **common)
    elif loc == "right":
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  borderaxespad=0.0, **common)
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                   ncol=len(labels), columnspacing=1.0, borderaxespad=0.0, **common)


def dos_xmax(*curves, xmax=None):
    """PhDOS upper limit: xmax if given, else the highest peak x DOS_MARGIN rounded
    up to DOS_ROUND (the free space on the right is left for the legend)."""
    peak = max(np.max(c) for c in curves)
    if xmax is not None:
        if xmax < peak:
            print(f"  WARNING: PhDOS limit {xmax} is below the highest peak ({peak:.1f})")
        return xmax
    step = DOS_ROUND if peak * DOS_MARGIN > DOS_ROUND else 1.0
    return step * np.ceil(peak * DOS_MARGIN / step)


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
def plot_band_dos(results_dir, name, ylim=None, outdir="figures/phonon", labels=None,
                  colors=None, xmax_dos=None, legend_loc="inside", formats=FORMATS):
    """
    One system: band structure + total DOS and element PDOS.

    labels      tick labels if band.yaml has none
    colors      {element: colour} overrides
    """
    set_style()
    segs_d, segs_f, yaml_labels = read_band_yaml(rpath(results_dir, name, "band.yaml"))
    dos_f, dos = read_total_dos(rpath(results_dir, name, "total_dos.dat"))
    pdos_f, pdos = read_element_pdos(rpath(results_dir, name, "element_pdos.dat"))
    ylim = ylim or freq_limits(segs_f)

    fig, (ax1, ax2) = band_dos_figure()
    draw_bands(ax1, segs_d, segs_f, MAIN_COLOR)
    for el, color in element_colors(pdos, colors).items():
        ax2.plot(pdos[el], pdos_f, color=color, lw=0.7, zorder=3, label=el)
    ax2.plot(dos, dos_f, color=MAIN_COLOR, lw=0.75, zorder=4, label="Total")
    dos_legend(fig, ax2, legend_loc)

    style_band_dos_axes(ax1, ax2, tick_positions(segs_d), labels or yaml_labels, ylim,
                        (0, dos_xmax(dos, xmax=xmax_dos)))
    save(fig, f"{name}_band_dos", outdir, formats)


def plot_band_compare(results_dir, name, ref_name, labels=None, highlight=None,
                      highlight_scale=1.0, ylim=None, outdir="figures/phonon",
                      xmax_dos=None, legend_loc="inside", formats=FORMATS):
    """
    Bands of `name` (blue) over `ref_name` (grey dashed) on the same path,
    with both total DOS. highlight="Nb" fills that element's PDOS of `name`
    (times highlight_scale), e.g. a dopant. labels = (name label, reference label).
    """
    set_style()
    d_d, d_f, klabels = read_band_yaml(rpath(results_dir, name, "band.yaml"))
    p_d, p_f, ref_klabels = read_band_yaml(rpath(results_dir, ref_name, "band.yaml"))
    if len(p_d) != len(d_d):
        raise ValueError(f"{name} and {ref_name} have different band paths")
    if klabels and ref_klabels and klabels != ref_klabels:
        print(f"  WARNING: path labels differ ({'-'.join(klabels)} vs {'-'.join(ref_klabels)})")
    dd_f, dd = read_total_dos(rpath(results_dir, name, "total_dos.dat"))
    pd_f, pd = read_total_dos(rpath(results_dir, ref_name, "total_dos.dat"))
    el_f, el = read_element_pdos(rpath(results_dir, name, "element_pdos.dat"))
    labels = labels or (name, ref_name)
    ylim = ylim or freq_limits(d_f, p_f)

    fig, (ax1, ax2) = band_dos_figure()
    draw_bands(ax1, rescale_to(p_d, d_d), p_f, REF_COLOR, aura=False, lw=0.5, ls="--",
               alpha=0.8, zorder=2)
    draw_bands(ax1, d_d, d_f, MAIN_COLOR, aura=False, lw=0.6, zorder=3)

    ax2.plot(pd, pd_f, color=REF_COLOR, lw=0.6, ls="--", zorder=3, label=labels[1])
    ax2.plot(dd, dd_f, color=MAIN_COLOR, lw=0.75, zorder=4, label=labels[0])
    extra = []
    if highlight and highlight in el:
        color = element_colors(el)[highlight]
        lab = highlight if highlight_scale == 1 else f"{highlight} (×{highlight_scale:g})"
        ax2.fill_betweenx(el_f, 0, highlight_scale * el[highlight], color=color,
                          alpha=0.4, lw=0, zorder=5, label=lab)
        extra = [highlight_scale * el[highlight]]
    dos_legend(fig, ax2, legend_loc)

    style_band_dos_axes(ax1, ax2, tick_positions(d_d), klabels, ylim,
                        (0, dos_xmax(dd, pd, *extra, xmax=xmax_dos)))
    save(fig, f"{name}_vs_{ref_name}_band_compare", outdir, formats)


def plot_formation_vib(path, outdir="figures/phonon", name="formation_vib",
                       formats=FORMATS):
    """
    (a) dF_vib(T)  (b) E_f(T) = E_f(static) + dF_vib(T), from a text file with
    three columns: T (K), dF_vib (eV), E_f (eV), e.g. for a defect or dopant.
    """
    set_style()
    T, dF, Ef = np.loadtxt(path, unpack=True)
    Ef_static = Ef[0] - dF[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 1.6), dpi=150,
                                   gridspec_kw={"wspace": 0.45})
    ax1.plot(T, dF * 1000, color=MAIN_COLOR, lw=0.9, zorder=3)
    ax1.axhline(0, color=ZERO_COLOR, lw=0.5, alpha=0.5, zorder=1)
    ax1.set_ylabel(r"$\Delta F_\mathrm{vib}$ (meV)", fontweight="bold", fontsize=8)

    ax2.plot(T, Ef, color=MAIN_COLOR, lw=0.9, zorder=3, label=r"$E_f(T)$")
    ax2.axhline(Ef_static, color=REF_COLOR, lw=0.6, ls="--", zorder=2, label="static")
    ax2.set_ylabel(r"$E_f$ (eV)", fontweight="bold", fontsize=8)
    ax2.legend(loc="lower left", frameon=False, fontsize=6, handlelength=1.2)

    for ax, tag in ((ax1, "(a)"), (ax2, "(b)")):
        ax.set_xlim(T[0], T[-1])
        ax.set_xlabel("Temperature (K)", fontweight="bold", fontsize=8)
        ax.tick_params(axis="both", which="both", direction="in", length=2.0, width=0.5,
                       top=False, right=False)
        ax.text(0.04, 0.95, tag, transform=ax.transAxes, va="top", fontweight="bold", fontsize=7)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontsize(6)
    save(fig, name, outdir, formats)


# ----------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Phonon figures from phonon.save_phonon files.")
    ap.add_argument("results_dir")
    ap.add_argument("names", nargs="+", help="system names (<name>_band.yaml, ...)")
    ap.add_argument("--outdir", default="figures/phonon")
    ap.add_argument("--compare", metavar="REF_NAME",
                    help="also plot every name over this reference")
    ap.add_argument("--highlight", help="element PDOS to fill in the comparison, e.g. Nb")
    args = ap.parse_args()

    available = [n for n in args.names if has_results(args.results_dir, n)]
    for n in set(args.names) - set(available):
        print(f"[{n}] skipped: result files missing in {args.results_dir}")
    if available:
        bands = {n: read_band_yaml(rpath(args.results_dir, n, "band.yaml"))[1] for n in available}
        ylim = freq_limits(*bands.values())            # common y range for all systems
        for n in available:
            print(f"{n}: min frequency on the path = {min(np.min(f) for f in bands[n]):.3f} THz")
            plot_band_dos(args.results_dir, n, ylim, outdir=args.outdir)
        if args.compare and has_results(args.results_dir, args.compare):
            for n in available:
                if n != args.compare:
                    try:
                        plot_band_compare(args.results_dir, n, args.compare, ylim=ylim,
                                          highlight=args.highlight, outdir=args.outdir)
                    except ValueError as err:
                        print(f"[{n}] comparison skipped: {err}")
