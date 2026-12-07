# ============================================================================================================
#  Project      : CONSENSUS AND SYNCHRONIZATION OF MULTI-AGENT SYSTEMS OVER FINITE FIELDS
#  File         : density_plot.py
#  Description  : Densities and cardinalities of the sets of invertible row-stochastic matrices
#                 over F_p for various matrix dimensions N and field characteristics p.
#  Authors      : Kristian Hengster-Movric, Simon Lehky, Farnaz Adib Yaghmaie
#  Copyright    : (c) 2026 Farnaz Adib Yaghmaie / Linkoping University
#                 (c) 2026 Simon Lehky / Czech Technical University in Prague
#  Year         : 2026
#  Repository   : https://github.com/simonlehky/synchronization-of-multi-agent-systems-over-finite-fields
#  License      : Czech Technical University in Prague, Linkoping University,
# ============================================================================================================

"""Densities and cardinalities of the matrix sets of generating_T_modulo_p.py over (N, p).

Quantities (QUANTITIES at the bottom of this file), all exact formulas from the paper:
    delta_RS   probability that one SAR trial succeeds, i.e. that a uniformly random row-stochastic
               matrix is invertible and not a permutation matrix,
                   delta^RS_{N,p} = (|G^RS_{N,p}| - N!) / p^{N(N-1)}
    delta_URS  share of the upper triangular matrices among the invertible row-stochastic
               non-permutation matrices,
                   delta^URS_{N,p} = |U^RS_{N,p}| / (|G^RS_{N,p}| - N!)
    card_U     number of matrices the UT method can generate,
                   |U^RS_{N,p}| = (p-1)^{N-1} p^{(N-1)(N-2)/2} - 1

Each quantity is printed as a table and plotted three times: as a surface over (N, p), against N
with one curve per p, and against p with one curve per N. The figures are saved to
fig/<quantity>_Np.pdf, fig/<quantity>_N.pdf and fig/<quantity>_p.pdf.
"""

from __future__ import annotations  # allows "int | None" type hints on Python < 3.10

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils import card_U_RS, delta_RS, delta_URS, is_prime, section, set_plot_style

HERE = Path(__file__).parent
FIG_DIR = HERE / "fig"  # figures, three PDF files per quantity

# function, axis label, colormap of the surface, color of the dots on it, and whether the
# quantity is a density in [0, 1] (then the value axis is fixed to [0, 1])
QUANTITIES = {
    "delta_RS": (delta_RS, r"Probability $\delta_{N,p}^{RS}$", "plasma", "black", True),
    "delta_URS": (delta_URS, r"Ratio $\delta_{N,p}^{URS}$", "cividis", "white", True),
    "card_U": (card_U_RS, r"Cardinality $|U_{N,p}^{RS}|$", "viridis", "black", False),
}

# font sizes in points: the figures are drawn large and scaled down in the paper
FONTS_3D = {"label": 18, "tick": 16}
FONTS_2D = {"label": 20, "tick": 18, "legend": 18}
N_LABEL = r"Matrix dimension $N$"
P_LABEL = r"Field characteristic $p$"


# ---------------------------------------------------------------------------------------------------------- #
# VALUES
# ---------------------------------------------------------------------------------------------------------- #
def evaluate(quantity: str, N_values: list[int], p_values: list[int]) -> np.ndarray:
    """Values of the quantity on the grid: Z[i, j] for p = p_values[i] and N = N_values[j]."""
    function = QUANTITIES[quantity][0]
    return np.array([[float(function(N, p)) for N in N_values] for p in p_values])


def print_table(quantity: str, N_values: list[int], p_values: list[int], Z: np.ndarray) -> None:
    """Table of the values, one row per p and one column per N."""
    section(f"{quantity} | rows p, columns N")
    integer = not QUANTITIES[quantity][4]
    cells = [[f"{z:.0f}" if integer else f"{z:.4f}" for z in row] for row in Z]
    width = max(len(c) for row in cells for c in row + [str(N) for N in N_values])
    print("p \\ N " + " ".join(f"{N:>{width}}" for N in N_values))
    for p, row in zip(p_values, cells):
        print(f"{p:>5} " + " ".join(f"{c:>{width}}" for c in row))


# ---------------------------------------------------------------------------------------------------------- #
# PLOTTING
# ---------------------------------------------------------------------------------------------------------- #
def sparse_tick_labels(values: list[int]) -> list[str]:
    """Labels for ticks at the given values, left empty where a tick is closer than 1/15 of the
    axis range to the previous label (e.g. p = 3 next to p = 2), so that no labels overlap."""
    min_gap = (values[-1] - values[0]) / 15
    labels, last = [], None
    for value in values:
        show = last is None or value - last >= min_gap
        labels.append(str(value) if show else "")
        last = value if show else last
    return labels


def plot_surface(quantity: str, N_values: list[int], p_values: list[int], Z: np.ndarray):
    """Surface over (N, p) with a dot at every computed value and a horizontal colorbar."""
    _, label, cmap, dot_color, is_density = QUANTITIES[quantity]
    X, Y = np.meshgrid(N_values, p_values)
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(projection="3d")
    surface = ax.plot_surface(X, Y, Z, cmap=cmap, alpha=0.7, edgecolor="none")
    ax.scatter(X.ravel(), Y.ravel(), Z.ravel(), c=dot_color, s=15, alpha=0.8)
    ax.set_xlabel(N_LABEL, fontsize=FONTS_3D["label"], labelpad=12)
    ax.set_ylabel(P_LABEL, fontsize=FONTS_3D["label"], labelpad=12)
    ax.set_zlabel(label, fontsize=FONTS_3D["label"], labelpad=12)
    ax.set_xticks(N_values)
    ax.set_yticks(p_values)
    ax.set_yticklabels(sparse_tick_labels(p_values))
    ax.tick_params(labelsize=FONTS_3D["tick"])
    if is_density:
        ax.set_zlim(0, 1)
    colorbar = fig.colorbar(surface, orientation="horizontal", pad=0.05, shrink=0.55,
                            fraction=0.05, aspect=25)
    colorbar.ax.tick_params(labelsize=FONTS_3D["tick"])
    return fig


def plot_curves(quantity: str, x_values: list[int], curve_values: list[int], Z: np.ndarray,
                x_label: str, curve_symbol: str, marker: str):
    """One curve over x_values for each value in curve_values; Z[i, j] belongs to
    curve_values[i] and x_values[j]. The legend is right of the axes, clear of the curves."""
    _, label, _, _, is_density = QUANTITIES[quantity]
    fig, ax = plt.subplots(figsize=(10, 5))
    for value, row in zip(curve_values, Z):
        ax.plot(x_values, row, marker=marker, label=f"${curve_symbol} = {value}$")
    ax.set_xlabel(x_label, fontsize=FONTS_2D["label"])
    ax.set_ylabel(label, fontsize=FONTS_2D["label"])
    ax.set_xticks(x_values)
    ax.tick_params(labelsize=FONTS_2D["tick"])
    if is_density:
        ax.set_ylim(0, 1.1)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=FONTS_2D["legend"])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_quantity(quantity: str, N_values: list[int], p_values: list[int]) -> list[Path]:
    """Compute the quantity, print it, draw its three figures and save them in FIG_DIR."""
    Z = evaluate(quantity, N_values, p_values)
    print_table(quantity, N_values, p_values, Z)
    figures = {"Np": plot_surface(quantity, N_values, p_values, Z),
               "N": plot_curves(quantity, N_values, p_values, Z, N_LABEL, "p", "o"),
               "p": plot_curves(quantity, p_values, N_values, Z.T, P_LABEL, "N", "s")}
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for kind, fig in figures.items():
        path = FIG_DIR / f"{quantity}_{kind}.pdf"
        fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    return paths


def main(quantities: list[str], N_values: list[int], p_values: list[int],
         N_values_card: list[int], p_values_card: list[int], show: bool, use_latex: bool) -> None:
    """Plot every quantity in the list: the densities over N_values and p_values, the cardinality,
    which grows much faster, over N_values_card and p_values_card."""
    unknown = [q for q in quantities if q not in QUANTITIES]
    if unknown:
        raise ValueError(f"quantities {unknown} unknown; available: {list(QUANTITIES)}")
    for p in [*p_values, *p_values_card]:
        if not is_prime(p):
            raise ValueError(f"p = {p} is not a prime")
    if min([*N_values, *N_values_card]) < 2:
        raise ValueError("the plots start at N = 2 (for N = 1, all sets are empty)")

    set_plot_style(use_latex)
    for quantity in quantities:
        is_density = QUANTITIES[quantity][4]
        grid = (N_values, p_values) if is_density else (N_values_card, p_values_card)
        for path in plot_quantity(quantity, *grid):
            print(f"figure:  {path}")
    if show:
        plt.show()


if __name__ == "__main__":
    # quantities to plot: "delta_RS" (SAR success probability), "delta_URS" (share of the upper
    # triangular matrices), "card_U" (number of upper triangular matrices)
    QUANTITIES_TO_PLOT = ["delta_RS", "card_U"]
    # matrix dimensions N and field characteristics p (primes) for the densities
    N_VALUES = list(range(2, 10))
    P_VALUES = [2, 3, 5, 7, 11, 13, 17, 19]
    # the same for the cardinality, which grows like p^{N^2/2}
    N_VALUES_CARD = [2, 3]
    P_VALUES_CARD = [2, 3, 5, 7]
    # True: also show the figures in windows; False: only save them to fig/
    SHOW = True
    # True: text typeset by LaTeX (needs TeX with cm-super); False: matplotlib's Computer Modern
    USE_LATEX = False
    main(QUANTITIES_TO_PLOT, N_VALUES, P_VALUES, N_VALUES_CARD, P_VALUES_CARD, SHOW, USE_LATEX)
