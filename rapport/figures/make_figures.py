"""Figures for the report. Run from the rapport/ folder:  python figures/make_figures.py

Reads data/cosmic_exome_subset.csv (a subset of COSMIC v3.6, exome version, 96 channels in
the standard COSMIC order) and writes vector PDFs to figures/.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
C = pd.read_csv(ROOT / "data" / "cosmic_exome_subset.csv", index_col=0)
# Reorder the 96 rows into the usual plotting order: grouped by substitution class, then by
# 5' base, then by 3' base (the file itself is sorted by 5' base first).
ORDER = [f"{a}[{s}]{b}" for s in ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"] for a in "ACGT" for b in "ACGT"]
C = C.loc[ORDER]

# Font: a Helvetica-like sans serif when available, otherwise matplotlib's default
for name in ["TeX Gyre Heros", "Helvetica", "Arial"]:
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({
    "font.size": 7.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "pdf.fonttype": 42,
})

# Standard COSMIC colours for the six substitution classes (readers of the field know them)
CLASSES = ["C>A", "C>G", "C>T", "T>A", "T>C", "T>G"]
COLOURS = ["#1EBFF0", "#050708", "#E62725", "#CBCACB", "#A1CE63", "#EDC8C5"]
INK, MUTED = "#222222", "#6b6b6b"


def colours_96():
    return [COLOURS[i // 16] for i in range(96)]


def profile_axis(ax, values, title=None, note=None, ymax=None, show_classes=True):
    """One 96-channel bar profile, COSMIC style."""
    x = np.arange(96)
    ax.bar(x, values * 100, width=0.72, color=colours_96(), linewidth=0)
    ymax = ymax or values.max() * 100 * 1.15
    ax.set_xlim(-0.8, 95.8)
    ax.set_ylim(0, ymax)
    ax.set_xticks([])
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=6.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    for i in range(1, 6):
        ax.axvline(16 * i - 0.5, color="#dddddd", linewidth=0.4, zorder=0)
    if show_classes:
        for i, (c, col) in enumerate(zip(CLASSES, COLOURS)):
            ax.add_patch(plt.Rectangle((16 * i - 0.4, ymax * 1.02), 15.8, ymax * 0.06,
                                       color=col, clip_on=False, linewidth=0))
            ax.text(16 * i + 7.5, ymax * 1.10, c, ha="center", va="bottom", fontsize=7, color=INK,
                    fontweight="bold")
    if title:
        y = 1.42 if show_classes else 1.04
        t = ax.text(0.0, y, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5,
                    color=INK, fontweight="bold")
        if note:
            ax.annotate("   " + note, xycoords=t, xy=(1, 0), va="bottom", fontsize=6.8, color=MUTED)


def cosine(a, b):
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def fig_signatures():
    """Three reference signatures: a biological cause, a second one, and an artefact that mimics it."""
    rows = [
        ("SBS7a", "Ultraviolet light (SBS7a)", "C>T at dipyrimidines; dominates melanoma"),
        ("SBS4", "Tobacco smoking (SBS4)", "mostly C>A; lung cancers of smokers"),
        ("SBS45", "Sequencing artefact (SBS45)", "C>A from oxidative DNA damage during library preparation"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 2.7), sharex=True,
                             gridspec_kw=dict(hspace=0.55, top=0.80, bottom=0.03, left=0.06, right=0.995))
    for k, (ax, (sig, title, note)) in enumerate(zip(axes, rows)):
        profile_axis(ax, C[sig].values, title=title, note=note, show_classes=(k == 0))
    cos = cosine(C["SBS4"].values, C["SBS45"].values)
    axes[2].text(0.995, 1.04, f"cosine similarity with SBS4 = {cos:.2f}", transform=axes[2].transAxes,
                 ha="right", va="bottom", fontsize=7, color=INK, fontweight="bold")
    fig.text(0.003, 0.5, "share of mutations", rotation=90, ha="left", va="center", fontsize=6.5,
             color=MUTED)
    fig.savefig(HERE / "fig_signatures.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return cos


def mini_profile(values, name, w=1.45, h=0.55):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.bar(np.arange(96), values, width=0.75, color=colours_96(), linewidth=0)
    ax.set_xlim(-0.8, 95.8)
    ax.axis("off")
    fig.savefig(HERE / name, transparent=True)
    plt.close(fig)


def mini_matrix(A, name, w, h, cmap):
    """A small grid of cells standing for a matrix. Drawn as vector cells so it stays sharp."""
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    A = (A / A.max()) ** 0.6   # gentle contrast boost, for legibility only
    ax.pcolormesh(A[::-1], cmap=cmap, vmin=0, vmax=1, edgecolors="white", linewidth=0.35)
    ax.set_aspect("auto")
    ax.axis("off")
    fig.savefig(HERE / name, transparent=True)
    plt.close(fig)


def fig_simulation():
    """Per-simulation results of notebook 02c for four variants, two scenarios (dot strips).

    Data: data/sim_02c_variants.csv, copied from resultats/02c/variantes_*.csv (10 seeds per
    scenario). Scenario A: rare signature SBS10a (easy); scenario B: SBS18 (hard, close to SBS4).
    """
    d = pd.read_csv(ROOT / "data" / "sim_02c_variants.csv")
    variants = [  # (key in the file, label), top to bottom
        ("référence", "Free NMF (reference)"),
        ("A, K = 7", "Exclude artefact tumours, K−1"),
        ("C + synthétique en départ", "Plate mask, detected plates"),
        ("C-oracle", "Plate mask, true plates"),
    ]
    scenarios = [("SBS10a", "A: rare = SBS10a", "#2a78d6", "o"),
                 ("SBS18", "B: rare = SBS18", "#eb6834", "s")]
    panels = [("cos_SBS4", "Tobacco signature (SBS4)", "cosine with truth", (0.70, 1.008)),
              ("cos_rare", "Rare signature", "cosine with truth", (0.60, 1.008)),
              ("ecart_proportions", "Exposure error", "share of mutations misassigned", (0.10, 0.50))]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.75), sharey=True,
                             gridspec_kw=dict(wspace=0.10, left=0.215, right=0.995, top=0.78, bottom=0.25))
    rng = np.random.default_rng(0)
    for ax, (col, title, xlabel, lim) in zip(axes, panels):
        for i, (key, _) in enumerate(variants):
            y0 = len(variants) - 1 - i
            ax.axhspan(y0 - 0.45, y0 + 0.45, color="#f4f4f2" if i % 2 == 0 else "white", zorder=0, lw=0)
            for j, (rare, _, colr, mk) in enumerate(scenarios):
                v = d[(d.variante == key) & (d.rare == rare)][col].values
                y = y0 + (0.16 if j == 0 else -0.16) + rng.uniform(-0.06, 0.06, len(v))
                ax.scatter(np.clip(v, *lim), y, s=11, marker=mk, color=colr, alpha=0.75,
                           edgecolors="white", linewidths=0.4, zorder=3)
                ax.plot([v.mean()] * 2, [y0 + (0.16 if j == 0 else -0.16) - 0.13,
                                         y0 + (0.16 if j == 0 else -0.16) + 0.13],
                        color=colr, lw=1.6, zorder=4, solid_capstyle="round")
        ax.set_xlim(*lim)
        ax.set_ylim(-0.55, len(variants) - 0.45)
        ax.set_title(title, fontsize=7.5, fontweight="bold", color=INK, loc="left", pad=3)
        ax.set_xlabel(xlabel, fontsize=6.5, color=MUTED, labelpad=2)
        ax.tick_params(colors=MUTED, labelsize=6.5, length=2)
        ax.set_xticks([0.7, 0.8, 0.9, 1.0] if col == "cos_SBS4" else
                      [0.6, 0.7, 0.8, 0.9, 1.0] if col == "cos_rare" else [0.1, 0.2, 0.3, 0.4, 0.5])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e6e6e6", lw=0.4, zorder=1)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
    axes[0].set_yticks(range(len(variants)))
    axes[0].set_yticklabels([lab for _, lab in variants][::-1], fontsize=7, color=INK)
    axes[0].tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], ls="", marker=mk, color=c, markersize=4, label=lab)
               for _, lab, c, mk in scenarios]
    handles.append(plt.Line2D([], [], color=MUTED, lw=1.6, label="mean of 10 simulations"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.215, 1.0), ncol=3, frameon=False,
               fontsize=6.8, handletextpad=0.3, columnspacing=1.4)
    fig.savefig(HERE / "fig_simulation.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_tcga_tobacco():
    """Tobacco in the masked variant on real tumours: one column at K = 6, two pieces at K = 7.

    Data: data/tcga_tobacco_profiles.csv, written by figures/export_tcga_profiles.py.
    """
    P = pd.read_csv(ROOT / "data" / "tcga_tobacco_profiles.csv", index_col=0).loc[ORDER]
    rows = [  # one panel each, left column then right column
        (C["SBS4"].values, "COSMIC SBS4", "tobacco smoking"),
        (P["tobacco_K6"].values, "K = 6, tobacco column", None),
        (P["tobacco_K7"].values, "K = 7, tobacco piece", None),
        (P["second_K7"].values, "K = 7, second free column", None),
    ]
    ymax = max(v.max() for v, _, _ in rows) * 100 * 1.08
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 1.75), sharey=True, gridspec_kw=dict(
        hspace=0.42, wspace=0.05, top=0.72, bottom=0.02, left=0.055, right=0.995))
    for ax, (v, title, note) in zip(axes.T.ravel(), rows):
        cosines = f"cos SBS4 {cosine(v, C['SBS4'].values):.2f}, SBS45 {cosine(v, C['SBS45'].values):.2f}"
        top = ax in axes[0]
        profile_axis(ax, v, title=title, note=note or cosines, ymax=ymax, show_classes=top)
    fig.text(0.003, 0.37, "share of mutations", rotation=90, ha="left", va="center", fontsize=6.5,
             color=MUTED)
    fig.savefig(HERE / "fig_tcga_tobacco.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_signatures_compact():
    """Single-column version: three reference profiles, flat panels, for a two-column paper."""
    rows = [("SBS7a", "Ultraviolet light (SBS7a)"),
            ("SBS4", "Tobacco smoking (SBS4)"),
            ("SBS45", "Sequencing artefact (SBS45)")]
    fig, axes = plt.subplots(3, 1, figsize=(3.31, 1.82), sharex=True,
                             gridspec_kw=dict(hspace=0.75, top=0.74, bottom=0.02,
                                              left=0.135, right=0.995))
    for k, (ax, (sig, title)) in enumerate(zip(axes, rows)):
        v = C[sig].values
        ax.bar(np.arange(96), v * 100, width=0.85, color=colours_96(), linewidth=0)
        ymax = v.max() * 100 * 1.08
        ax.set_xlim(-0.8, 95.8); ax.set_ylim(0, ymax); ax.set_xticks([])
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=5, length=1.5, pad=1)
        ax.set_yticks([0, round(v.max() * 100)])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v_, _: f"{v_:.0f}%"))
        for i in range(1, 6):
            ax.axvline(16 * i - 0.5, color="#e2e2e2", linewidth=0.3, zorder=0)
        if k == 0:   # class bands and labels, once
            for i, (c, col) in enumerate(zip(CLASSES, COLOURS)):
                ax.add_patch(plt.Rectangle((16 * i - 0.4, ymax * 1.06), 15.8, ymax * 0.10,
                                           color=col, clip_on=False, linewidth=0))
                ax.text(16 * i + 7.5, ymax * 1.22, c, ha="center", va="bottom", fontsize=4.6,
                        color=INK, fontweight="bold")
        ax.text(0.0, 1.42 if k == 0 else 1.02, title, transform=ax.transAxes, ha="left",
                va="bottom", fontsize=5.6, color=INK, fontweight="bold")
    axes[2].text(1.0, 1.02, f"cosine with SBS4 = {cosine(C['SBS4'].values, C['SBS45'].values):.2f}",
                 transform=axes[2].transAxes, ha="right", va="bottom", fontsize=5.6, color=INK,
                 fontweight="bold")
    fig.text(0.004, 0.45, "share of mutations", rotation=90, ha="left", va="center",
             fontsize=5, color=MUTED)
    fig.savefig(HERE / "fig_signatures_compact.pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


if __name__ == "__main__":
    fig_simulation()
    fig_signatures_compact()
    fig_tcga_tobacco()
    cos = fig_signatures()
    # Pieces of Figure 1. The tumour profile is an illustrative mixture, not a real tumour.
    mix = 0.5 * C["SBS4"] + 0.3 * C["SBS5"] + 0.2 * C["SBS1"]
    mini_profile(mix.values, "fig1_profile.pdf")
    blues = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fc", "#2f5d8a"])
    greens = matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#f5faf3", "#3f7a3a"])
    oranges = matplotlib.colors.LinearSegmentedColormap.from_list("o", ["#fdf7f1", "#b0592b"])
    # Illustrative factors (not data): X is built as S times E so the picture is consistent.
    rng = np.random.default_rng(1)
    S_ill = rng.gamma(0.5, 1.0, (12, 3))
    E_ill = rng.gamma(0.5, 1.0, (3, 14))
    mini_matrix(S_ill @ E_ill, "fig1_X.pdf", 1.10, 0.95, blues)
    mini_matrix(S_ill, "fig1_S.pdf", 0.26, 0.95, greens)
    mini_matrix(E_ill, "fig1_E.pdf", 1.10, 0.24, oranges)
    print(f"Figures written to {HERE}. cosine(SBS4, SBS45) = {cos:.3f}")
