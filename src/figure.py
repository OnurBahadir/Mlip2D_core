"""
Publication figures from the results of md.py, phonon.py and band.py.

    import figure
    figure.plot_md_temperature(["ScSI_300K.txt", "ScSI_600K.txt"],
                               labels=["300 K", "600 K"], filepath="md_energy")
    figure.plot_phonon(ph, filepath="ScSI_phonon")              # ph from phonon.calculate_phonon
    figure.plot_phonon_dos(ph, filepath="ScSI_phonon_dos")
    figure.plot_band("band/ScSI/bands.json", output_file="ScSI_band")
    figure.plot_band_and_dos("band/ScSI/bands.json", "band/ScSI/dos.json",
                             output_file="ScSI_band_dos")

Nothing here is tied to one material: k/q-point labels come from the band
path that was computed, and element colours from ELEMENT_COLORS (ScXI colours)
with a fallback palette for any other element. Pass element_colors={...} to
override. bandfigure.py and phononfigure.py reuse the style helpers below.
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
import numpy as np  # noqa: E402

MAIN_COLOR = "#5D9CEC"          # bands / total DOS
DOWN_COLOR = "#E4572E"          # spin-down bands
REF_COLOR = "#8C8C8C"           # reference structure in comparisons
ZERO_COLOR = "#e48a8a"          # zero line (E_F, 0 THz)

# colours of the ScXI papers; other elements get FALLBACK_COLORS in order
ELEMENT_COLORS = {"Nb": "#EA4335", "Sc": "#34A853", "S": "#FBBC05", "Se": "#FBBC05",
                  "Te": "#FBBC05", "I": "#95339E"}
FALLBACK_COLORS = ["#34A853", "#FBBC05", "#95339E", "#EA4335", "#00ACC1",
                   "#8D6E63", "#F06292", "#7CB342", "#5E35B1", "#FB8C00"]
MD_COLORS = ["#5D9CEC", "#EA4335", "#34A853", "#FBBC05", "#95339E", "#00ACC1"]


# ============================================================
# STYLE HELPERS (shared with bandfigure.py / phononfigure.py)
# ============================================================

def set_style():
    """SciencePlots 'science' + 'nature' if installed, otherwise a similar manual style."""
    try:
        import scienceplots  # noqa: F401
        plt.style.use(['science', 'nature', 'no-latex'])
    except ImportError:
        plt.style.use('seaborn-v0_8-ticks')
        plt.rcParams.update({
            'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
            'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
            'xtick.direction': 'in', 'ytick.direction': 'in', 'pdf.fonttype': 42,
        })


def element_colors(symbols, overrides=None):
    """{element: colour} for the given elements (in their order)."""
    table = {**ELEMENT_COLORS, **(overrides or {})}
    out, used = {}, set()
    for el in dict.fromkeys(symbols):
        if el in table and table[el] not in used:
            out[el] = table[el]
        else:      # unknown element, or its colour is taken (S and Te in one structure)
            out[el] = next((c for c in FALLBACK_COLORS if c not in used and
                            c not in out.values()), "black")
        used.add(out[el])
    return out


def pretty_label(label):
    """'G' -> 'Γ'; break labels such as 'X,K' or 'X|K' -> 'X|K'."""
    parts = str(label).replace(",", "|").split("|")
    return "|".join("Γ" if p in ("G", "Gamma", r"$\Gamma$", "Γ") else p for p in parts)


def nice_ceil(v):
    """Round upper limit: 7.3 -> 7.5, 26 -> 30, 47.5 -> 50."""
    if v <= 0:
        return 1.0
    step = 10 ** np.floor(np.log10(v))
    return float(np.ceil(v / step * 2) / 2 * step)


def save_figure(fig, filepath, formats=("png", "pdf"), dpi=600):
    """Save as <filepath without extension>.<ext> for every format."""
    if not filepath:
        return
    base, _ = os.path.splitext(filepath)
    if os.path.dirname(base):
        os.makedirs(os.path.dirname(base), exist_ok=True)
    for ext in formats:
        fig.savefig(f"{base}.{ext}", dpi=dpi, bbox_inches='tight', format=ext)
    print(f"  saved {base}.({'/'.join(formats)})")


def _bottom_ticks(ax):
    ax.tick_params(axis='both', which='both', length=0)
    ax.tick_params(axis='x', which='major', bottom=True, top=False,
                   length=2.0, width=0.5, direction='in')


# ============================================================
# MD
# ============================================================

def plot_md_temperature(files, labels=None, colors=None, filepath=None,
                        ymin=None, ymax=None, column="Epot[eV]", per_atom=None,
                        formats=("png", "pdf")):
    """
    Energy (or temperature, column="T[K]") vs time from md.py log files
    (ASE MDLogger: Time[ps] Etot[eV] Epot[eV] Ekin[eV] T[K]); raw data faint,
    moving average bold, mean dotted.

    labels, colors  one per file; None uses the file names and MD_COLORS
    per_atom        number of atoms to divide the energy by (optional)
    """
    import pandas as pd

    labels = labels or [os.path.splitext(os.path.basename(f))[0] for f in files]
    colors = colors or [MD_COLORS[i % len(MD_COLORS)] for i in range(len(files))]
    plt.style.use('seaborn-v0_8-ticks')
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'Arial', 'sans-serif'],
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'axes.linewidth': 1.2, 'pdf.fonttype': 42, 'figure.dpi': 150,
    })
    fig, ax = plt.subplots(figsize=(6, 4))

    for file_name, label, color in zip(files, labels, colors):
        try:
            df = pd.read_csv(file_name, sep=r'\s+', engine='python')
            df = df.apply(pd.to_numeric, errors='coerce').dropna()   # repeated headers
            time = df['Time[ps]']
            y = df[column] / (per_atom if per_atom else 1)

            ax.plot(time, y, color=color, lw=0.5, alpha=0.15, zorder=1)      # raw
            window = max(2, int(len(df) * 0.002))
            ax.plot(time, y.rolling(window=window, center=True).mean(),
                    color=color, lw=2.0, label=label, zorder=3)              # trend
            ax.axhline(y.mean(), color=color, lw=0.8, ls=':', alpha=0.5, zorder=2)
        except Exception as e:
            print(f"  error while reading {file_name}: {e}")

    ylabel = {"T[K]": "Temperature (K)", "Etot[eV]": "Total energy (eV)",
              "Ekin[eV]": "Kinetic energy (eV)"}.get(column, "Energy (eV)")
    if per_atom and column != "T[K]":
        ylabel = ylabel.replace("(eV)", "(eV/atom)")
    ax.set_xlabel("Time (ps)", fontsize=14, fontweight='bold', labelpad=10)
    ax.set_ylabel(ylabel, fontsize=14, fontweight='bold', labelpad=10)
    ax.legend(loc='upper right', frameon=False, fontsize=11, handlelength=2)
    ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    ax.grid(axis='y', linestyle='--', alpha=0.3, zorder=0)
    if ymin is not None or ymax is not None:
        ax.set_ylim(ymin, ymax)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        lab.set_fontsize(12)
    fig.tight_layout()
    save_figure(fig, filepath, formats)
    return fig


plot_md_tempeture = plot_md_temperature      # old name


# ============================================================
# ELECTRONIC BANDS AND DOS (band.py output)
# ============================================================

def load_bands(json_file):
    """bands.json -> (energies [nspin, nk, nbands], x, tick x, tick labels, reference)."""
    from ase.io.jsonio import read_json
    bs = read_json(json_file)
    x, X, labels = bs.path.get_linear_kpoint_axis()
    return (np.asarray(bs.energies), np.asarray(x), np.asarray(X),
            [pretty_label(lab) for lab in labels], float(bs.reference))


def load_dos(dos_json):
    """
    dos.json (band.py) -> (energies, total DOS on that grid, {element: PDOS},
    fermi_level). The total DOS is interpolated onto the PDOS grid when the
    two grids differ.
    """
    with open(dos_json) as f:
        d = json.load(f)
    e = np.asarray(d['energies'])
    total = np.asarray(d['total_dos'])
    if 'total_energies' in d and len(d['total_energies']) == len(total):
        total = np.interp(e, np.asarray(d['total_energies']), total, left=0, right=0)
    elif len(total) != len(e):          # old files: rebuild it from the PDOS
        total = np.sum([np.asarray(v) for v in d.get('pdos', {}).values()], axis=0)
    pdos = {el: np.asarray(v) for el, v in d.get('pdos', {}).items()}
    return e, total, pdos, float(d['fermi_level'])


def _draw_bands(ax, x, E, ref, lw=1.2):
    for b in range(E.shape[2]):
        ax.plot(x, E[0, :, b] - ref, color=MAIN_COLOR, lw=lw, alpha=0.9, zorder=3)
    if E.shape[0] > 1:
        for b in range(E.shape[2]):
            ax.plot(x, E[1, :, b] - ref, color=DOWN_COLOR, lw=lw * 0.8, ls='--',
                    alpha=0.7, zorder=3)


def plot_band(json_file='bands.json', output_file='band_structure', ylim=(-3, 3),
              reference=None, formats=("png", "pdf")):
    """Band structure relative to the Fermi level (or to `reference`, eV)."""
    E, x, X, labels, ef = load_bands(json_file)
    ref = ef if reference is None else reference
    print(f"  {os.path.basename(json_file)}: {E.shape[0]} spin, {E.shape[1]} k points, "
          f"{E.shape[2]} bands, E_F = {ef:.4f} eV")

    fig, ax = plt.subplots(figsize=(4, 4), dpi=150)
    _draw_bands(ax, x, E, ref)
    ax.set_ylabel(r'$E - E_\mathrm{F}$ (eV)' if reference is None else 'Energy (eV)',
                  fontsize=12, fontweight='bold')
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(ylim)
    ax.set_xticks(X)
    ax.set_xticklabels(labels, fontweight='bold', fontsize=11)
    for lab in ax.get_yticklabels():
        lab.set_fontweight('bold')
        lab.set_fontsize(11)
    ax.axhline(0, color='k', ls='--', lw=0.5, alpha=0.5)
    for t in X[1:-1]:
        ax.axvline(t, color='gray', ls=':', lw=0.8)
    fig.tight_layout()
    save_figure(fig, output_file, formats)
    return fig


def plot_band_and_dos(bands_json='bands.json', dos_json='dos.json',
                      output_file='band_dos', ylim=(-4, 4), dos_xlim=None,
                      element_colors_override=None, formats=("png", "pdf")):
    """Band structure (left) and total DOS + element PDOS (right), E_F = 0."""
    E, x, X, labels, ef = load_bands(bands_json)
    e, total, pdos, dos_ef = load_dos(dos_json)
    e = e - dos_ef

    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.0, 3.5), dpi=150, sharey=True,
                                   gridspec_kw={'width_ratios': [3, 1], 'wspace': 0.05})
    for t in X:
        ax1.axvline(t, color='black', ls='-', lw=0.4, alpha=0.2, zorder=1)
    ax1.axhline(0, color=ZERO_COLOR, ls='--', lw=0.8, alpha=0.8, zorder=2)
    _draw_bands(ax1, x, E, ef)
    ax1.set_ylabel(r'$E - E_\mathrm{F}$ (eV)', fontsize=10, fontweight='bold')
    ax1.set_xlim(x[0], x[-1])
    ax1.set_ylim(ylim)
    ax1.set_xticks(X)
    ax1.set_xticklabels(labels, fontweight='bold', fontsize=9)

    ax2.axhline(0, color=ZERO_COLOR, ls='--', lw=0.8, alpha=0.8, zorder=2)
    for el, color in element_colors(pdos, element_colors_override).items():
        ax2.plot(pdos[el], e, color=color, lw=1.0, zorder=4, label=el)
    ax2.plot(total, e, color=MAIN_COLOR, lw=1.2, zorder=5, label="Total")
    ax2.fill_betweenx(e, 0, total, color=MAIN_COLOR, alpha=0.15, zorder=3)
    window = (e >= ylim[0]) & (e <= ylim[1])
    peak = float(total[window].max()) if window.any() else float(total.max())
    ax2.set_xlim(dos_xlim or (0, nice_ceil(1.25 * peak)))
    ax2.set_xlabel('DOS', fontsize=10, fontweight='bold')
    ax2.legend(loc="upper right", frameon=False, fontsize=8, handlelength=1.0)

    for ax in (ax1, ax2):
        _bottom_ticks(ax)
        for lab in ax.get_xticklabels():
            lab.set_fontweight('bold')
            lab.set_fontsize(9)
    ax1.tick_params(axis='y', which='major', left=True, length=3.0, width=0.8,
                    direction='in', labelleft=True)
    ax2.tick_params(axis='y', which='major', left=False, right=False, labelleft=False)
    ax2.tick_params(axis='x', labelbottom=False)
    for lab in ax1.get_yticklabels():
        lab.set_fontweight('bold')
        lab.set_fontsize(9)
    fig.tight_layout(pad=0.5)
    save_figure(fig, output_file, formats)
    return fig


# ============================================================
# PHONONS (phonopy object from phonon.calculate_phonon)
# ============================================================

def phonon_ticks(phonons):
    """
    Tick positions and labels of the computed phonon band path, taken from
    phonopy (labels and path connections given to run_band_structure). A
    break in the path gives a combined label such as 'K|M'.
    """
    bs = phonons.band_structure
    dist = bs.get_distances() if hasattr(bs, "get_distances") else bs.distances
    labels = getattr(bs, "labels", None)
    conn = getattr(bs, "path_connections", None)
    ticks = [dist[0][0]] + [seg[-1] for seg in dist]
    if not labels:
        return ticks, [""] * len(ticks)
    labels = [pretty_label(lab) for lab in labels]
    conn = list(conn) if conn is not None else [True] * (len(dist) - 1) + [False]
    out, li = [labels[0]], 1
    for i in range(len(dist)):
        lab = labels[li] if li < len(labels) else ""
        li += 1
        if not conn[i] and i < len(dist) - 1 and li < len(labels):
            lab = f"{lab}|{labels[li]}"
            li += 1
        out.append(lab)
    return ticks, out


def phonon_ylim(frequencies, imag_tol=0.1):
    """Imaginary modes (< -imag_tol THz) are shown; Γ-point noise keeps 0 as the bottom."""
    fmin = min(np.min(seg) for seg in frequencies)
    fmax = max(np.max(seg) for seg in frequencies)
    lower = 1.1 * fmin if fmin < -imag_tol else 0.0
    return lower, 1.05 * fmax


def _draw_phonon_bands(ax, q_distances, frequencies, color=MAIN_COLOR):
    for q_seg, freq_seg in zip(q_distances, frequencies):
        for branch in np.asarray(freq_seg).T:
            ax.plot(q_seg, branch, color=color, lw=2.5, alpha=0.05, zorder=2)   # soft glow
            ax.plot(q_seg, branch, color=color, lw=1.2, alpha=0.15, zorder=2)
            ax.plot(q_seg, branch, color=color, lw=0.75, alpha=1.0, zorder=3)   # main line


def plot_phonon(phonons, ref_ph=None, ylim=None, filepath=None,
                formats=("png", "tiff", "pdf")):
    """
    Phonon band structure. ref_ph = (q lists, frequency lists) per mode, e.g.
    digitised reference data, drawn as red dashed lines on the same path.
    """
    set_style()
    band_data = phonons.get_band_structure_dict()
    q_distances = band_data["distances"]
    frequencies = band_data["frequencies"]
    ticks, labels = phonon_ticks(phonons)

    fig, ax1 = plt.subplots(figsize=(3.5, 2.625), dpi=150)
    for t in ticks:
        ax1.axvline(t, color="black", lw=0.4, ls="-", alpha=0.2, zorder=1)
    _draw_phonon_bands(ax1, q_distances, frequencies)

    if ref_ph:
        q_min, q_max = ticks[0], ticks[-1]
        for mode in range(len(ref_ph[1])):
            y_vals = np.array(ref_ph[1][mode])
            x_vals = np.array(ref_ph[0][mode])
            x_norm = q_min + (x_vals - x_vals.min()) * (q_max - q_min) / (x_vals.max() - x_vals.min())
            ax1.plot(x_norm, y_vals, color="white", lw=1.2, zorder=4)
            ax1.plot(x_norm, y_vals, color="#EA4335", lw=0.6, ls="--", alpha=0.9, zorder=5)

    ax1.set_ylabel("Frequency (THz)")
    ax1.set_xlim(ticks[0], ticks[-1])
    ax1.set_ylim(ylim or phonon_ylim(frequencies))
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels)
    _bottom_ticks(ax1)
    ax1.tick_params(axis='y', which='major', left=True, right=False, length=2.0,
                    width=0.5, labelleft=True)
    ax1.axhline(0, color=ZERO_COLOR, lw=0.5, alpha=0.5, zorder=1)
    fig.tight_layout(pad=0.5)
    save_figure(fig, filepath, formats)
    return fig


def plot_phonon_dos(phonons, xlim_dos=None, xticks_dos=None, ylim=None, filepath=None,
                    element_colors_override=None, formats=("png", "tiff", "pdf")):
    """Phonon band structure (left) and total DOS + element PDOS (right)."""
    from phonon import element_pdos

    set_style()
    band_data = phonons.get_band_structure_dict()
    q_distances = band_data["distances"]
    frequencies = band_data["frequencies"]
    ticks, labels = phonon_ticks(phonons)

    dos_data = phonons.get_total_dos_dict()
    dos_freqs, dos_values = dos_data["frequency_points"], dos_data["total_dos"]
    try:
        pdos_freqs, pdos = element_pdos(phonons)
    except Exception as err:
        print(f"  no PDOS ({err}); only the total DOS is drawn")
        pdos_freqs, pdos = None, {}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.625), dpi=150, sharey=True,
                                   gridspec_kw={'width_ratios': [3, 1], 'wspace': 0.05})
    for t in ticks:
        ax1.axvline(t, color=MAIN_COLOR, lw=0.4, ls="-", alpha=0.2, zorder=1)
    _draw_phonon_bands(ax1, q_distances, frequencies)

    for el, color in element_colors(pdos, element_colors_override).items():
        ax2.plot(pdos[el], pdos_freqs, color=color, lw=0.7, zorder=3, label=el)
    ax2.plot(dos_values, dos_freqs, color=MAIN_COLOR, lw=0.75, zorder=3, label="Total")
    ax2.legend(loc="upper right", frameon=False, fontsize=7, handlelength=0.9,
               borderaxespad=0.1)

    ax1.set_ylabel("Frequency (THz)", fontweight='bold', fontsize=8)
    ax1.set_xlim(ticks[0], ticks[-1])
    ax1.set_ylim(ylim or phonon_ylim(frequencies))
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(labels, fontweight='bold', fontsize=6)
    ax2.set_xlabel("PhDOS", fontweight='bold', fontsize=8)
    ax2.set_xlim(xlim_dos or (0, nice_ceil(1.25 * float(np.max(dos_values)))))
    if xticks_dos is not None:
        ax2.set_xticks(xticks_dos)

    for ax in (ax1, ax2):
        _bottom_ticks(ax)
        ax.axhline(0, color=ZERO_COLOR, lw=0.5, alpha=0.5, zorder=1)
    ax1.tick_params(axis='y', which='major', left=True, right=False, length=2.0,
                    width=0.5, labelleft=True)
    ax2.tick_params(axis='y', which='major', left=False, right=False, labelleft=False)
    for lab in ax1.get_yticklabels():
        lab.set_fontweight('bold')
    for lab in ax2.get_xticklabels():
        lab.set_fontweight('bold')
        lab.set_fontsize(6)
    fig.tight_layout(pad=0.5)
    save_figure(fig, filepath, formats)
    return fig


# ============================================================
# OPTICS (text files with energy, absorption, conductivity)
# ============================================================

def _visible_band(axes, y_maxes, xlim):
    """Visible-light colour band (1.60 - 3.26 eV) behind the curves."""
    gradient = np.linspace(1, 0, 256).reshape(1, -1)
    for ax, y_max in zip(axes, y_maxes):
        ax.imshow(gradient, aspect='auto', cmap='turbo',
                  extent=[1.60, 3.26, 0, y_max], zorder=0, alpha=0.9)
        ax.set_aspect('auto')
        ax.set_xlim(xlim)
        ax.set_ylim(0, y_max)


def plot_photoelectric_properties(txt_file, output_file='photoelectric', erange=(0, 6),
                                  sigma_scale=100.0, formats=("png", "pdf")):
    """
    (a) absorption and (b) optical conductivity along x and, if present, y.

    txt_file columns: energy, alpha_x, [alpha_y,] sigma_x, [sigma_y]; values may
    be written as complex numbers '(a+bj)', only the real part is used. A
    one-direction file has three columns (energy, alpha, sigma).
    """
    if not os.path.exists(txt_file):
        print(f"  data file not found: {txt_file}")
        return
    rows = []
    with open(txt_file) as f:
        for line in f.readlines()[1:]:
            parts = line.split()
            try:
                rows.append([complex(p).real for p in parts])
            except ValueError:
                continue
    data = np.array(rows)
    e = data[:, 0]
    if data.shape[1] >= 5:
        alpha, sigma = data[:, 1:3].T, data[:, 3:5].T * sigma_scale
        names = ("$x$-axis", "$y$-axis")
    else:
        alpha, sigma = data[:, 1:2].T, data[:, 2:3].T * sigma_scale
        names = ("$x$-axis",)
    keep = (e >= erange[0]) & (e <= erange[1])

    plt.style.use('default')
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'axes.linewidth': 1.5, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.major.width': 1.2, 'ytick.major.width': 1.2,
        'xtick.major.size': 5, 'ytick.major.size': 5,
        'font.size': 11, 'axes.labelsize': 13, 'legend.fontsize': 10,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0), dpi=150,
                                   gridspec_kw={'wspace': 0.25})
    colors = ("magenta", "forestgreen")
    for k, name in enumerate(names):
        ax1.plot(e[keep], alpha[k][keep], color=colors[k], lw=1.5, label=name)
        ax2.plot(e[keep], sigma[k][keep], color=colors[k], lw=1.5, label=name)
    y1 = max(float(a[keep].max()) for a in alpha) * 1.3 or 1.0
    y2 = max(float(s[keep].max()) for s in sigma) * 1.3 or 1.0

    ax1.set_xlabel('Photon energy (eV)')
    ax1.set_ylabel(r'Absorption ($10^5$ cm$^{-1}$)')
    ax2.set_xlabel('Photon energy (eV)')
    ax2.set_ylabel(r'Re[$\sigma$] ($10^2$ A V$^{-1}$ cm$^{-1}$)')
    for ax, tag in ((ax1, '(a)'), (ax2, '(b)')):
        ax.text(-0.12, 1.05, tag, transform=ax.transAxes, fontsize=14,
                fontweight='bold', va='top')
        ax.legend(loc='upper left', frameon=True, edgecolor='black', framealpha=1)
    _visible_band((ax1, ax2), (y1, y2), erange)
    save_figure(fig, output_file, formats)
    return fig


def plot_photoelectric_properties2(txt_file, output_file='photoelectric', **kwargs):
    """Old name for the x/y (five-column) files, whose sigma was not rescaled."""
    kwargs.setdefault("sigma_scale", 1.0)
    return plot_photoelectric_properties(txt_file, output_file, **kwargs)
