"""NLD figure style for matplotlib.

    import nld_figstyle as nld
    nld.setup()                              # LaTeX text, NLD palette, sizes
    fig, ax = nld.figure("single", 55)       # 90 mm wide, 55 mm tall
    ax.plot(t, x)                            # series take fig-1 ... fig-7 in order
    nld.save(fig, "timeseries")              # vector PDF (and a 300 dpi PNG)

Requires a LaTeX installation (MacTeX, TeX Live). Without one, setup()
falls back to matplotlib's Computer Modern mathtext.
"""
import os
import shutil
import matplotlib as mpl
import matplotlib.pyplot as plt

# NLD figure palette (design system tokens fig-1 ... fig-12, fig-ref, fig-axis).
# Twelve data colors since 2026-10-28; seven from 2026-10-24, five before that.
# The SERIES colors are no longer brand-specific: they are MATLAB's default
# ColorOrder plus the house color-vision additions, the set that governs every
# venue for plots and figures (David's ruling, 2026-10-28), so one figure serves
# paper, talk and poster without recoloring. The brand still owns REF, AXIS, the
# copper accent and the white panel below, and the identity colors in
# nld-style.sty are untouched -- those remain the palette for templates, docs
# and illustrations that are not plots.
#
# ORDER IS DELIBERATE -- the early entries are the most distinguishable, keeping
# MATLAB's blue-then-orange opening. Measured worst pair among the first n under
# simulated deuteranopia: n=2 71.7, n=3 21.9, n=4 14.2, n=5 13.0, n=6 10.3, n=7 9.7,
# falling to 2.1 across all twelve. The FIRST THREE are mutually
# distinguishable in order; the largest mutually safe SUBSET is four, which held
# for every alternative set measured and is a property of the color space rather
# than of this palette. Past four series, stop asking color to carry the
# distinction and add marker shape or dash style.
COLORS = ["#0072BD",   # blue
          "#D95319",   # orange
          "#A2142F",   # darkred
          "#00897B",   # teal
          "#EDB120",   # yellow
          "#4DBEEE",   # cyan
          "#77AC30",   # green
          "#8C8C1A",   # olive
          "#8C5A2B",   # brown
          "#D726A0",   # magenta
          "#7E2F8E",   # purple
          "#E8252A"]   # red

# Pairs effectively identical under deuteranopia; never give them different
# series in one panel unless marker or dash separates them. All but orange+red
# involve entries 8-12: the extra five exist to give distinct NAMED colors to
# bind to entities across panels, not to put twelve categories in one panel.
DO_NOT_PAIR = [
    ("#D95319", "#E8252A"),       # orange + red, dE 2.1
    ("#8C8C1A", "#E8252A"),       # olive + red, dE 3.0
    ("#0072BD", "#D726A0"),       # blue + magenta, dE 4.4
    ("#00897B", "#7E2F8E"),       # teal + purple, dE 4.4
    ("#A2142F", "#8C5A2B"),       # darkred + brown, dE 4.5
    ("#D95319", "#8C8C1A")]       # orange + olive, dE 5.0

REF = "#8A8578"      # reference / linear-model curves, always dashed
AXIS = "#132433"     # axes, ticks, labels, annotation text

MM = 1 / 25.4        # inches per millimetre
WIDTH = {"single": 90, "onehalf": 140, "double": 190}   # mm; common journal column widths

LINE = 1.25          # pt, data lines (use 1.5 for fig-4 ochre)
THIN = 0.75          # pt, reference lines, axes


def setup(usetex=True):
    """Apply the NLD style to every figure made afterwards."""
    if usetex and shutil.which("latex") is None and os.path.isdir("/Library/TeX/texbin"):
        os.environ["PATH"] += os.pathsep + "/Library/TeX/texbin"
    usetex = usetex and shutil.which("latex") is not None
    mpl.rcParams.update({
        "text.usetex": usetex,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "text.latex.preamble": r"\usepackage{amsmath}",
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
        "lines.linewidth": LINE,
        "axes.linewidth": THIN, "axes.edgecolor": AXIS, "axes.labelcolor": AXIS,
        "xtick.color": AXIS, "ytick.color": AXIS, "text.color": AXIS,
        "xtick.major.width": THIN, "ytick.major.width": THIN,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.grid": False,
        "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.bbox": None,   # keep the exact journal width
        "pdf.fonttype": 42,
    })
    return usetex


def figure(width="single", height_mm=55, nrows=1, ncols=1, **kw):
    """Figure at a journal width ('single', 'onehalf', 'double' or mm)."""
    w = WIDTH.get(width, width) if isinstance(width, str) else width
    return plt.subplots(nrows, ncols, figsize=(w * MM, height_mm * MM),
                        constrained_layout=True, **kw)


def ref_line(ax, x, y, **kw):
    """Reference or linear-model curve: fig-ref, dashed, thin."""
    return ax.plot(x, y, color=REF, ls=(0, (4, 2)), lw=THIN + 0.25, **kw)


def panel_label(ax, label):
    """Panel label '(a)' in the upper-left corner, outside the data."""
    ax.text(-0.02, 1.02, label, transform=ax.transAxes, ha="right", va="bottom")


def save(fig, name, outdir=".", png=True):
    """Vector PDF for papers; 300 dpi PNG for slides and the web."""
    fig.savefig(os.path.join(outdir, name + ".pdf"))
    if png:
        fig.savefig(os.path.join(outdir, name + ".png"), dpi=300)
