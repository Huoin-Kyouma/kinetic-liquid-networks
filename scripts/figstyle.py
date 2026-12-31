"""Common style for the paper figures: serif text, open axes, legends outside the data region, PDF + PNG output."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": True, "axes.spines.right": True, "xtick.top": True, "ytick.right": True, "axes.linewidth": 0.7,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5, "xtick.minor.visible": True, "ytick.minor.visible": True,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def save(fig, name, dirs=("results/figures", "paper/figs")):
    """Write name.pdf (vector) and name.png (300 dpi) into every directory."""
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        fig.savefig(f"{d}/{name}.pdf")
        fig.savefig(f"{d}/{name}.png", dpi=300)
    plt.close(fig)
