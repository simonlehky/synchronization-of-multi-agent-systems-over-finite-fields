# ============================================================================================================
#  Project      : CONSENSUS AND SYNCHRONIZATION OF MULTI-AGENT SYSTEMS OVER FINITE FIELDS
#  File         : utils.py
#  Description  : General tools for sync_over_finite_fields.py: loading the systems, linear algebra
#                 over F_p, saving and loading the results, the printed report and the plots.
#  Authors      : Kristian Hengster-Movric, Simon Lehky, Farnaz Adib Yaghmaie
#  Copyright    : (c) 2026 Simon Lehky / Czech Technical University in Prague
#  Year         : 2026
#  Repository   : https://github.com/simonlehky/synchronization-of-multi-agent-systems-over-finite-fields
#  License      : Czech Technical University in Prague, Linkoping University,
# ============================================================================================================

"""General tools for sync_over_finite_fields.py (the consensus method itself, i.e.
the network model, the protocol and the analysis, is in that file).

Sections:
    SYSTEMS          loading the systems from systems_leaderless.yaml or systems_pinning.yaml
    LINEAR ALGEBRA   matrix powers, characteristic polynomials and nilpotency over F_p
    DATA             saving and loading the results of a run (.npz)
    REPORT           printed output
    PLOTTING         trajectory and heatmap figures, sized for the Automatica template

All arithmetic is integer arithmetic modulo p.
"""

from __future__ import annotations  # allows "int | None" type hints on Python < 3.10

import logging
import shutil
from dataclasses import dataclass, fields
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# ---------------------------------------------------------------------------------------------------------- #
# SYSTEMS
# ---------------------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class System:
    """One multi-agent system over F_p (all matrices reduced to entries in {0, ..., p-1})."""
    name: str          # used in the printed report and in the names of the saved files
    description: str
    p: int             # field characteristic (prime)
    A: np.ndarray      # n x n single-agent dynamics x(k+1) = A x(k) + B u(k)
    B: np.ndarray      # n x m input matrix
    K: np.ndarray      # m x n cooperative feedback gain (A - BK nilpotent)
    E: np.ndarray      # N x N graph matrix: agent i uses the state of agent j iff E[i, j] != 0
    G: np.ndarray | None  # pinning: N x N diagonal pinning gains (None: leaderless)
    k_max: int         # number of simulated steps
    seed: int          # seed of the random initial state (fixed for reproducible runs)


def is_prime(p: int) -> bool:
    return p >= 2 and all(p % q for q in range(2, int(p ** 0.5) + 1))


def system_from_dict(name: str, data: dict, pinning: bool) -> System:
    """Build a System from one YAML entry, checking that all fields are present and consistent.

    Pinning systems need the pinning gains G, leaderless systems must not have them.
    """
    required = {"p", "A", "B", "K", "E", "k_max"} | ({"G"} if pinning else set())
    missing = required - data.keys()
    if missing:
        raise ValueError(f"system '{name}': missing field(s) {sorted(missing)}")
    if not pinning and "G" in data:
        raise ValueError(f"system '{name}': a leaderless system has no pinning gains G")

    p = int(data["p"])
    if not is_prime(p):
        raise ValueError(f"system '{name}': p = {p} is not a prime")
    A, B, K, E = (np.array(data[key], dtype=int) % p for key in ("A", "B", "K", "E"))

    for key, M in (("A", A), ("B", B), ("K", K), ("E", E)):
        if M.ndim != 2:
            raise ValueError(f"system '{name}': {key} must be a list of rows, e.g. [[0], [1]]")
    n, m, N = A.shape[0], B.shape[1], E.shape[0]
    if A.shape != (n, n) or E.shape != (N, N):
        raise ValueError(f"system '{name}': A and E must be square")
    if B.shape != (n, m) or K.shape != (m, n):
        raise ValueError(f"system '{name}': shapes do not fit: A {A.shape}, B {B.shape}, K {K.shape} "
                         f"(need n x n, n x m, m x n)")

    G = None
    if pinning:
        G = np.array(data["G"], dtype=int) % p
        if G.shape != (N, N) or np.count_nonzero(G - np.diag(np.diag(G))):
            raise ValueError(f"system '{name}': G must be an N x N diagonal matrix, N = {N}")

    return System(name=name, description=str(data.get("description", "")), p=p, A=A, B=B, K=K,
                  E=E, G=G, k_max=int(data["k_max"]), seed=int(data.get("seed", 1)))


def load_system(path: Path, name: str, pinning: bool = False) -> System:
    """The system with the given name from a YAML file (with pinning gains G if pinning)."""
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict) or not config.get("systems"):
        raise ValueError(f"{path}: expected a 'systems' section with at least one system")
    systems = config["systems"]
    if name not in systems:
        raise ValueError(f"system '{name}' not found in {path.name}; available: {list(systems)}")
    return system_from_dict(name, systems[name], pinning)


# ---------------------------------------------------------------------------------------------------------- #
# LINEAR ALGEBRA OVER F_p
# ---------------------------------------------------------------------------------------------------------- #
def mat_pow_mod(M: np.ndarray, k: int, p: int) -> np.ndarray:
    """M^k over F_p, reducing after every product so that entries stay in {0, ..., p-1}."""
    R = np.eye(M.shape[0], dtype=int)
    for _ in range(k):
        R = (R @ M) % p
    return R


def charpoly_mod(M: np.ndarray, p: int) -> list[int]:
    """Coefficients of det(lambda I - M) over F_p, highest power first.

    Uses the Faddeev-LeVerrier recursion. It divides by k = 1, ..., s, which is impossible
    modulo p once k >= p, so it runs in exact integer arithmetic (dtype=object holds Python
    integers, which never overflow) and reduces modulo p only at the end.
    """
    M = np.array(M, dtype=object)
    s = M.shape[0]
    I = np.eye(s, dtype=int).astype(object)
    Mk = np.zeros((s, s), dtype=int).astype(object)
    coeffs = [1]
    for k in range(1, s + 1):
        Mk = M @ Mk + coeffs[-1] * I
        coeffs.append(-np.trace(M @ Mk) // k)  # exact division over the integers
    return [int(c) % p for c in coeffs]


def nilpotency_index(M: np.ndarray, p: int) -> int | None:
    """Smallest k >= 1 with M^k = 0 over F_p, or None if M is not nilpotent."""
    for k in range(1, M.shape[0] + 1):
        if not mat_pow_mod(M, k, p).any():
            return k
    return None


def poly_str(coeffs: list[int], var: str = "λ") -> str:
    """Readable polynomial from a coefficient list, e.g. [1, 2, 0] -> 'λ^2 + 2λ'."""
    degree = len(coeffs) - 1
    terms = []
    for i, c in enumerate(coeffs):
        if c == 0:
            continue
        d = degree - i
        power = "" if d == 0 else (var if d == 1 else f"{var}^{d}")
        terms.append(power if (c == 1 and d > 0) else f"{c}{power}")
    return " + ".join(terms) if terms else "0"


# ---------------------------------------------------------------------------------------------------------- #
# DATA
# ---------------------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Results:
    """Everything one run produces: the system, the trajectories and their analysis.

    With a leader, the agents are the N followers followed by the leader: X[k, N] = x_0(k), and
    alpha(k) = x_0(k), so eps_i(k) = x_i(k) - x_0(k) is the error delta_i(k) of follower i.
    """
    name: str            # system name from the YAML file
    p: int               # field characteristic
    A: np.ndarray        # system matrices, as simulated
    B: np.ndarray
    K: np.ndarray
    E: np.ndarray        # graph matrix (with a leader: the N x N follower graph)
    G: np.ndarray        # pinning gains (leaderless: all zero)
    leader: bool         # True: pinning control, the last agent in X is the leader
    seed: int            # seed of the random initial state
    w: np.ndarray        # consensus weights: alpha(k) = sum_i w_i x_i(k)
    X: np.ndarray        # shape (k_max + 1, agents, n): X[k, i] = x_(i+1)(k), with a leader X[k, N] = x_0(k)
    alpha: np.ndarray    # shape (k_max + 1, n): common trajectory alpha(k)
    eps: np.ndarray      # shape (k_max + 1, agents, n): eps_i(k) = x_i(k) - alpha(k)
    err: np.ndarray      # shape (k_max + 1,): ||eps(k)||_0, the number of nonzero entries
    k_sync: int | None   # first step from which eps(k) = 0 (None: not within the run)


def save_results(results: Results, directory: Path) -> Path:
    """Save the results to <directory>/<name>.npz and return the file path.

    Load them again with load_results(), or in plain numpy with np.load(path), e.g.
    np.load(path)["X"]. A run that did not synchronize is stored with k_sync = -1.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{results.name}.npz"
    data = {f.name: getattr(results, f.name) for f in fields(results)}
    data["k_sync"] = -1 if results.k_sync is None else results.k_sync
    np.savez(path, **data)
    return path


def load_results(path: Path) -> Results:
    """Results saved by save_results()."""
    with np.load(path) as data:
        values = {f.name: data[f.name] for f in fields(Results)}
    k_sync = int(values["k_sync"])
    values.update(name=str(values["name"]), p=int(values["p"]), seed=int(values["seed"]),
                  leader=bool(values["leader"]), k_sync=None if k_sync < 0 else k_sync)
    return Results(**values)


# ---------------------------------------------------------------------------------------------------------- #
# REPORT
# ---------------------------------------------------------------------------------------------------------- #
def state_str(x: np.ndarray, p: int) -> str:
    """Compact state, e.g. [1, 0, 2] -> '102' (comma-separated if p > 10)."""
    return ("" if p <= 10 else ",").join(map(str, x))


def print_trajectories(X: np.ndarray, p: int, leader: bool = False) -> None:
    """Table with one row per step and one column per agent (with a leader, x_0 comes last)."""
    N = X.shape[1]
    names = [f"x_{i + 1}" for i in range(N - 1 if leader else N)] + (["x_0"] if leader else [])
    width = max(len(state_str(X[0, 0], p)), len(names[-1]))
    print(f"{'k':>4}  " + "  ".join(name.rjust(width) for name in names))
    for k, Xk in enumerate(X):
        print(f"{k:>4}  " + "  ".join(state_str(x, p).rjust(width) for x in Xk))


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# ---------------------------------------------------------------------------------------------------------- #
# PLOTTING
# ---------------------------------------------------------------------------------------------------------- #
# All text is set in Computer Modern, the LaTeX font, in one of two ways (USE_LATEX in main):
#   use_latex = True:  every label is typeset by LaTeX itself, exactly as in the paper
#                      (needs a TeX installation with the cm-super package, which the full
#                      MacTeX / TeX Live include; plotting takes a few seconds longer);
#   use_latex = False: matplotlib's own copy of Computer Modern (works without TeX; a
#                      blackboard-bold \mathbb{F}, if used, comes from the similar STIX font).
PLOT_STYLE = {"font.family": "serif", "font.serif": ["cmr10"],  # Computer Modern Roman
              "mathtext.fontset": "cm",                         # Computer Modern in formulas
              "axes.formatter.use_mathtext": True,              # tick numbers in the same font
              "text.usetex": False, "pdf.fonttype": 42, "ps.fonttype": 42}

LATEX_STYLE = {"text.usetex": True, "font.family": "serif",
               "font.serif": ["Computer Modern Roman"],
               "text.latex.preamble": r"\usepackage{amsmath,amssymb}"}  # amssymb: \mathbb


def set_plot_style(use_latex: bool) -> None:
    """Apply the plot style, typeset by LaTeX if asked for and a LaTeX installation exists."""
    matplotlib.rcParams.update(PLOT_STYLE)
    if use_latex:
        if shutil.which("latex") is None:
            raise RuntimeError("USE_LATEX = True needs a LaTeX installation (the 'latex' "
                               "command was not found); install one or set USE_LATEX = False")
        matplotlib.rcParams.update(LATEX_STYLE)
    logging.getLogger("fontTools").setLevel(logging.ERROR)  # hide harmless font-embedding notes


BLUE, ORANGE, YELLOW, VIOLET = "#0072BD", "#D95319", "#EDB120", "#7E2F8E"
GREEN, LIGHT_BLUE, DARK_RED = "#77AC30", "#4DBEEE", "#A2142F"
SERIES_COLORS = [BLUE, ORANGE, YELLOW, VIOLET, GREEN, LIGHT_BLUE, DARK_RED]

ZERO_COLOR = "#dcdcdc"        # neutral gray for the zero element of F_p (heatmaps)
ALPHA_COLOR = "#d0d0d0"       # gray band of the common trajectory alpha (trajectories)
VALUE_COLORS = SERIES_COLORS  # heatmaps: one color per nonzero element of F_p
AGENT_COLORS = SERIES_COLORS  # trajectories: one color per agent
INK = "black"                 # all text, axes, ticks, grid, legend frames and error bars

# line styles of the trajectory plot: matplotlib drawstyle for each name
LINE_STYLES = {"stairs": "steps-post",  # value held from step k until the jump at step k+1
               "linear": "default"}     # straight lines between the values at consecutive steps


def check_line_style(line_style: str) -> None:
    if line_style not in LINE_STYLES:
        raise ValueError(f"line style '{line_style}' unknown; available: {list(LINE_STYLES)}")


# Both figures are sized for the Automatica template (two columns on A4): one column is
# 239 pt = 3.31 in wide, the body text is 10 pt and the captions are 9 pt. The figures are
# drawn at their printed size, so with \includegraphics[width=\columnwidth] the font sizes
# below are exactly the sizes in the paper (for a figure* across both columns, use 6.97 in).
# There is no main title: in the paper, the figure caption takes its place.
FIG_WIDTH = 3.31       # inches
FONTS = {"title": 8, "label": 8, "tick": 7, "legend": 7.5}
FIELD_SYMBOL = r"\mathbb{F}"  # the field in the labels (as in the paper); r"\mathcal{F}" for calligraphic
ROW_HEIGHT = 0.11      # height of one heatmap row (agent or alpha), in inches (fits 8 pt labels)
ERROR_ROWS = 6         # height of the bottom panel of both figures, in heatmap rows

# legends: one horizontal row in a box, centered below all panels
LEGEND_STYLE = {"loc": "outside lower center", "frameon": True, "fancybox": False,
                "framealpha": 1, "edgecolor": INK, "fontsize": FONTS["legend"],
                "borderpad": 0.4, "columnspacing": 1.0, "handlelength": 1.4,
                "handleheight": 1.0, "handletextpad": 0.4,
                "borderaxespad": 0.1}  # legend at the bottom edge: a small gap below "Step k"


def make_figure(N: int, n: int):
    """Figure with n state panels and one bottom panel, shared by both plots of a system.

    Both figures of a system get the same size and the same panel heights (a state panel is
    as tall as N agent rows plus the alpha row of the heatmap), so they line up side by side.
    """
    state_rows = N + 1.4  # N agent rows, a thin gap and the alpha row
    height = ROW_HEIGHT * (n * state_rows + ERROR_ROWS) + 0.2 * n + 0.8  # + titles and legend
    fig, axes = plt.subplots(n + 1, 1, figsize=(FIG_WIDTH, height), sharex=True,
                             gridspec_kw={"height_ratios": [state_rows] * n + [ERROR_ROWS]},
                             layout="constrained")
    fig.get_layout_engine().set(h_pad=0.02, w_pad=0.02, hspace=0.04)
    return fig, axes


def x_ticks(k_max: int) -> np.ndarray:
    """Step labels: every 2nd step for short runs, every 4th for long ones."""
    return np.arange(0, k_max + 1, 2 if k_max <= 24 else 4)


def style_axes(ax) -> None:
    """Thin black left and bottom axes with a dotted horizontal grid."""
    ax.tick_params(labelsize=FONTS["tick"], labelcolor=INK, color=INK,
                   length=2.5, width=0.5, pad=2)
    ax.yaxis.grid(True, color=INK, linewidth=0.4, linestyle=":")  # thin dotted black grid
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.5)


def component_title(c: int) -> str:
    """Panel title for state component c (0-based): x_{i,c+1}(k), the (c+1)-th entry of x_i(k)."""
    return f"State $x_{{i,{c + 1}}}(k)$"


def set_title(ax, title: str) -> None:
    """Bold panel title. With LaTeX, the formula is bold as well (\\boldmath, as in LaTeX
    headings); without LaTeX only the words are, since matplotlib's copy of Computer Modern
    has no bold italic for the formula."""
    if matplotlib.rcParams["text.usetex"]:
        ax.set_title(r"\textbf{\boldmath " + title + "}", fontsize=FONTS["title"], color=INK, pad=3)
    else:
        ax.set_title(title, fontsize=FONTS["title"], fontfamily="cmb10", color=INK, pad=3)


def set_xlabel(ax) -> None:
    """The step axis label "Step k"."""
    ax.set_xlabel("Step $k$", fontsize=FONTS["label"], color=INK, labelpad=2)


def set_ylabel(ax, text: str) -> None:
    """Y-axis label in the same style as the "Step k" label."""
    ax.set_ylabel(text, fontsize=FONTS["label"], color=INK, labelpad=2)


def mark_sync(axes, ax_note, x: float, y: float, k_sync: int) -> None:
    """Dashed line at the synchronization step in every panel, with a note in one panel."""
    for a in axes:
        a.axvline(x, color=INK, linewidth=0.7, linestyle="--")
    ax_note.annotate(f"synchronized\nfrom $k = {k_sync}$", xy=(x, y), xytext=(4, 0),
                     textcoords="offset points", fontsize=FONTS["tick"], color=INK,
                     va="center", linespacing=1.3,
                     bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})  # hides the grid


def plot_heatmaps(X: np.ndarray, alpha: np.ndarray, err: np.ndarray, k_sync: int | None,
                  p: int, leader: bool = False) -> plt.Figure:
    """Heatmaps of all states (one panel per state component) and the size of the error.

    In each panel, the rows are the agents 1..N plus the common trajectory alpha, the
    columns are the steps, and the color is the value in F_p. The agents are synchronized
    once every column has a single color, equal to the alpha row below it. With a leader
    (the last agent in X), the bottom row is the leader, agent 0, which alpha equals.
    """
    if leader:
        X = X[:, :-1]  # the followers; the leader is drawn as the bottom row
    k_max, N, n = X.shape[0] - 1, X.shape[1], X.shape[2]
    if p - 1 > len(VALUE_COLORS):
        raise ValueError(f"only {len(VALUE_COLORS) + 1} distinct colors: p <= {len(VALUE_COLORS) + 1}")
    cmap = ListedColormap([ZERO_COLOR] + VALUE_COLORS[:p - 1])
    field = f"${FIELD_SYMBOL}_{{{p}}}$"

    fig, axes = make_figure(N, n)

    # cell edges: steps on the x-axis; agents, a thin empty gap row, then alpha on the y-axis
    x_edges = np.arange(k_max + 2) - 0.5
    y_edges = np.r_[np.arange(N + 1), N + 0.4, N + 1.4]
    row_centers = np.r_[np.arange(N) + 0.5, N + 0.9]
    row_labels = [str(i + 1) for i in range(N)] + ["0" if leader else r"$\alpha$"]

    for c, ax in enumerate(axes[:n]):
        gap = np.full((1, k_max + 1), np.nan)
        Z = np.vstack([X[:, :, c].T, gap, alpha[None, :, c]])  # rows: agents, gap, alpha
        ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(Z), cmap=cmap,
                      vmin=-0.5, vmax=p - 0.5, edgecolors="white", linewidth=0.6)
        ax.set_yticks(row_centers, row_labels)
        set_ylabel(ax, "Agent $i$")
        ax.invert_yaxis()  # agent 1 on top
        set_title(ax, component_title(c))
        ax.tick_params(length=0, pad=2, labelsize=FONTS["tick"], labelcolor=INK)
        ax.tick_params(axis="y", labelsize=FONTS["label"], labelcolor=INK)
        for spine in ax.spines.values():
            spine.set_visible(False)

    # size of the synchronization error: ||eps(k)||_0, the number of nonzero entries of eps(k)
    ax = axes[-1]
    ax.bar(np.arange(k_max + 1), err, width=0.7, color=INK)
    ax.set_ylim(0, N * n)
    ax.set_yticks(range(0, N * n + 1, n))  # multiples of n: the most one agent can contribute
    set_ylabel(ax, "Mismatches")
    set_title(ax, r"Synchronization error $\|\delta(k)\|_0$" if leader
              else r"Synchronization error $\|\varepsilon(k)\|_0$")
    set_xlabel(ax)
    ax.set_xticks(x_ticks(k_max))
    style_axes(ax)

    # mark the step from which all agents agree
    if k_sync is not None:
        mark_sync(axes, ax, k_sync - 0.5, 0.7 * N * n, k_sync)

    # legend: one swatch per field element
    handles = [Patch(facecolor=cmap(v), label=str(v)) for v in range(p)]
    label = Patch(color="none", label=f"Value in {field}:")  # text-only first entry
    legend = fig.legend(handles=[label] + handles, ncol=p + 1, **LEGEND_STYLE)
    legend.get_frame().set_linewidth(0.5)
    fig.align_ylabels(axes)
    return fig


def plot_trajectories(X: np.ndarray, alpha: np.ndarray, eps: np.ndarray, k_sync: int | None,
                      p: int, line_width: float = 1.0, line_style: str = "stairs",
                      leader: bool = False) -> plt.Figure:
    """Discrete-time trajectories: one panel per state component, plus each agent's distance to alpha.

    The values in F_p are drawn as levels 0, ..., p-1. Each agent is shifted slightly up or down
    so that agents with equal values stay visible instead of hiding behind each other.
    line_style "stairs" holds every value from step k until the jump at step k+1, which matches
    the discrete-time dynamics; "linear" joins consecutive values by straight lines.
    line_width is the width of these lines. With a leader (the last agent in X), the gray band
    is the leader, agent 0, which alpha equals.
    """
    check_line_style(line_style)
    drawstyle = LINE_STYLES[line_style]
    if leader:
        X, eps = X[:, :-1], eps[:, :-1]  # the followers; the leader is drawn as the gray band
    k_max, N, n = X.shape[0] - 1, X.shape[1], X.shape[2]
    if N > len(AGENT_COLORS):
        raise ValueError(f"at most {len(AGENT_COLORS)} agents can get distinct colors")
    k = np.arange(k_max + 1)
    offsets = (np.arange(N) - (N - 1) / 2) * 0.1  # small vertical shifts, centered on the true value
    field = f"${FIELD_SYMBOL}_{{{p}}}$"
    marker = {"marker": "o", "markersize": 2.5, "markeredgewidth": 0}

    fig, axes = make_figure(N, n)

    # state components: agents as thin lines with markers, alpha as a wide gray band behind them
    for c, ax in enumerate(axes[:n]):
        ax.plot(k, alpha[:, c], color=ALPHA_COLOR, linewidth=5, drawstyle=drawstyle,
                solid_capstyle="butt" if line_style == "stairs" else "round", zorder=1)
        for i in range(N):
            ax.plot(k, X[:, i, c] + offsets[i], linewidth=line_width, drawstyle=drawstyle,
                    color=AGENT_COLORS[i], zorder=2, **marker)
        ax.set_yticks(range(p))
        ax.set_ylim(-0.5, p - 0.5)
        set_ylabel(ax, f"Value in {field}")
        set_title(ax, component_title(c))
        style_axes(ax)

    # distance to the common trajectory: ||x_i(k) - alpha(k)||_0, the number of entries
    # in which x_i(k) differs from alpha(k)
    ax = axes[-1]
    dist = np.count_nonzero(eps, axis=2)  # shape (k_max + 1, N)
    for i in range(N):
        ax.plot(k, dist[:, i] + 0.5 * offsets[i], linewidth=line_width, drawstyle=drawstyle,
                color=AGENT_COLORS[i], **marker)
    ax.set_ylim(-0.4, n + 0.4)
    ax.set_yticks(range(n + 1))
    set_ylabel(ax, "Mismatches")
    set_title(ax, r"Distance $\|x_i(k) - x_0(k)\|_0$" if leader
              else r"Distance $\|x_i(k) - \alpha(k)\|_0$")
    set_xlabel(ax)
    ax.set_xticks(x_ticks(k_max))
    style_axes(ax)

    if k_sync is not None:
        # stairs: the value of step k_sync starts exactly at k_sync; linear: mark between the steps
        x_sync = k_sync if line_style == "stairs" else k_sync - 0.5
        mark_sync(axes, ax, x_sync, 0.7 * n, k_sync)

    # legend: "Agent:", one entry 1..N per agent, then the alpha band (with a leader: agent 0)
    label = Patch(color="none", label="Agent:")  # text-only first entry
    agents = [Line2D([], [], color=AGENT_COLORS[i], linewidth=1.2, label=str(i + 1),
                     **{**marker, "markersize": 3.2}) for i in range(N)]
    band = Line2D([], [], color=ALPHA_COLOR, linewidth=5, solid_capstyle="butt",
                  label="0 (leader)" if leader else r"$\alpha$")
    legend = fig.legend(handles=[label] + agents + [band], ncol=N + 2,
                        **{**LEGEND_STYLE, "handlelength": 1.6})
    legend.get_frame().set_linewidth(0.5)
    fig.align_ylabels(axes)
    return fig


def plot_results(results: Results, directory: Path, line_width: float = 1.0,
                 line_style: str = "stairs") -> list[Path]:
    """Draw both figures of a run and save them as PDF in <directory>; return the file paths."""
    r = results
    directory.mkdir(parents=True, exist_ok=True)
    figures = {"trajectories": plot_trajectories(r.X, r.alpha, r.eps, r.k_sync, r.p,
                                                 line_width, line_style, r.leader),
               "heatmaps": plot_heatmaps(r.X, r.alpha, r.err, r.k_sync, r.p, r.leader)}
    paths = []
    for kind, fig in figures.items():
        path = directory / f"{r.name}_{kind}.pdf"
        fig.savefig(path)
        paths.append(path)
    return paths
