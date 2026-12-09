# ============================================================================================================
#  Project      : CONSENSUS AND SYNCHRONIZATION OF MULTI-AGENT SYSTEMS OVER FINITE FIELDS
#  File         : utils.py
#  Description  : General tools for generating_graph_topologies.py: linear algebra over F_p, matrix
#                 checks, sizes of the matrix sets, printed report, plot style and graph drawing.
#  Authors      : Kristian Hengster-Movric, Simon Lehky, Farnaz Adib Yaghmaie
#  Copyright    : (c) 2026 Farnaz Adib Yaghmaie / Linkoping University
#                 (c) 2026 Simon Lehky / Czech Technical University in Prague
#  Year         : 2026
#  Repository   : https://github.com/simonlehky/synchronization-of-multi-agent-systems-over-finite-fields
#  License      : BSD-3-Clause, see LICENSE in the repository root
# ============================================================================================================

"""General tools for generating_graph_topologies.py (the generation methods themselves are there).

Sections:
    SAMPLE GRAPHS    loading the sample graphs of the paper from paper_topologies.yaml
    LINEAR ALGEBRA   modular inverse, rank, determinant, inverse, linear systems and characteristic
                     polynomial
    MATRIX CHECKS    row-stochastic, permutation and admissible graph matrices
    CARDINALITIES    sizes of the sets the methods sample from
    REPORT           printed output
    PLOTTING         plot style, drawing of directed graphs and placement of their edge weights

Notation, as in the paper:
    M^RS_{N,p}     row-stochastic N x N matrices over F_p, T 1 = 1
    G^RS_{N,p}     invertible matrices in M^RS_{N,p}
    P_N            N x N permutation matrices, a subgroup of G^RS_{N,p}
    U^RS_{N,p}     upper triangular matrices in G^RS_{N,p} other than I_N
    UB^RS_{N,p,k}  upper block-triangular matrices in G^RS_{N,p} with k diagonal blocks of size
                   m = N/k, other than permutation matrices

All arithmetic is integer arithmetic modulo the prime p.
"""

from __future__ import annotations  # allows "int | None" type hints on Python < 3.10

import logging
import math
import os
import shutil

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path


# ---------------------------------------------------------------------------------------------------------- #
# SAMPLE GRAPHS
# ---------------------------------------------------------------------------------------------------------- #
def load_sample_graphs(path: str | os.PathLike) -> tuple[int, int, int, dict[str, list[np.ndarray]]]:
    """N, p, the number of diagonal blocks k of UBT and the numbered graph matrices of every method
    from a YAML file such as paper_topologies.yaml, with all entries reduced modulo p."""
    name = os.path.basename(path)
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict) or not config.get("graphs"):
        raise ValueError(f"{name}: expected N, p, blocks and a 'graphs' section")
    N, p, k = int(config["N"]), int(config["p"]), int(config["blocks"])
    graphs = {}
    for method, numbered in config["graphs"].items():
        if sorted(numbered) != list(range(1, len(numbered) + 1)):
            raise ValueError(f"{name}: the graphs of {method} must be numbered 1, 2, 3, ...")
        graphs[method] = [np.array(numbered[n], dtype=np.int64) % p for n in range(1, len(numbered) + 1)]
        wrong = [n for n, E in enumerate(graphs[method], start=1) if E.shape != (N, N)]
        if wrong:
            raise ValueError(f"{name}: graphs {wrong} of {method} must be N x N matrices, N = {N}")
    return N, p, k, graphs


# ---------------------------------------------------------------------------------------------------------- #
# LINEAR ALGEBRA
# ---------------------------------------------------------------------------------------------------------- #
def is_prime(p: int) -> bool:
    return p >= 2 and all(p % q for q in range(2, int(p ** 0.5) + 1))


def mod_inverse(a: int, p: int) -> int:
    """Inverse of a modulo the prime p, a^(p-2) by Fermat's little theorem."""
    a = int(a) % p
    if a == 0:
        raise ZeroDivisionError("0 has no inverse modulo p")
    return pow(a, p - 2, p)


def gaussian_elimination(M: np.ndarray, p: int) -> tuple[np.ndarray, int, int]:
    """Row echelon form R of M over F_p, the rank of M and the number of row swaps.

    Column by column, a row with a nonzero entry is swapped up to become the pivot row and its
    multiples are subtracted from the rows below it, so that the column is zero below the pivot.
    """
    R = np.array(M, dtype=np.int64) % p
    n_rows, n_cols = R.shape
    rank, swaps = 0, 0
    for c in range(n_cols):
        if rank == n_rows:
            break
        nonzero = np.flatnonzero(R[rank:, c])
        if nonzero.size == 0:  # no pivot in this column
            continue
        k = rank + int(nonzero[0])
        if k != rank:
            R[[rank, k]] = R[[k, rank]]
            swaps += 1
        inv_pivot = mod_inverse(R[rank, c], p)
        for i in range(rank + 1, n_rows):
            if R[i, c]:
                R[i] = (R[i] - (R[i, c] * inv_pivot % p) * R[rank]) % p
        rank += 1
    return R, rank, swaps


def det_mod(M: np.ndarray, p: int) -> int:
    """Determinant of the square matrix M over F_p: the product of the pivots of its row echelon
    form, with the sign flipped for every row swap (0 if M is singular)."""
    n = M.shape[0]
    R, rank, swaps = gaussian_elimination(M, p)
    if rank < n:
        return 0
    det = (-1) ** swaps
    for i in range(n):
        det = det * int(R[i, i]) % p
    return det % p


def inverse_mod(M: np.ndarray, p: int) -> np.ndarray:
    """Inverse of the square matrix M over F_p by Gauss-Jordan elimination of [M | I]."""
    n = M.shape[0]
    A = np.hstack([np.array(M, dtype=np.int64) % p, np.eye(n, dtype=np.int64)])
    for c in range(n):
        nonzero = np.flatnonzero(A[c:, c])
        if nonzero.size == 0:
            raise ValueError("the matrix is singular over F_p")
        k = c + int(nonzero[0])
        A[[c, k]] = A[[k, c]]
        A[c] = A[c] * mod_inverse(A[c, c], p) % p  # pivot scaled to 1
        for i in range(n):
            if i != c and A[i, c]:
                A[i] = (A[i] - A[i, c] * A[c]) % p
    return A[:, n:]


def solve_mod(A: np.ndarray, b: np.ndarray, p: int) -> tuple[np.ndarray, list[np.ndarray]] | None:
    """All solutions of A x = b over F_p, by Gauss-Jordan elimination of [A | b]: a particular
    solution x0 and a basis v_1, v_2, ... of the null space of A, so that the solutions are
    x0 + c_1 v_1 + c_2 v_2 + ... with c_i in F_p; None if there is no solution."""
    R = np.hstack([np.array(A, dtype=np.int64) % p, np.array(b, dtype=np.int64).reshape(-1, 1) % p])
    n = R.shape[1] - 1
    pivots: list[int] = []
    for c in range(n):
        row = len(pivots)
        if row == R.shape[0]:
            break
        nonzero = np.flatnonzero(R[row:, c])
        if nonzero.size == 0:  # no pivot in this column: a free unknown
            continue
        k = row + int(nonzero[0])
        R[[row, k]] = R[[k, row]]
        R[row] = R[row] * mod_inverse(R[row, c], p) % p  # pivot scaled to 1
        for i in range(R.shape[0]):
            if i != row and R[i, c]:
                R[i] = (R[i] - R[i, c] * R[row]) % p
        pivots.append(c)
    if np.any(R[len(pivots):, n]):  # a row 0 = b_i != 0
        return None
    x0 = np.zeros(n, dtype=np.int64)
    x0[pivots] = R[:len(pivots), n]
    basis = []
    for free in (c for c in range(n) if c not in pivots):
        v = np.zeros(n, dtype=np.int64)
        v[free] = 1
        v[pivots] = -R[:len(pivots), free] % p
        basis.append(v)
    return x0, basis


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
# MATRIX CHECKS
# ---------------------------------------------------------------------------------------------------------- #
def is_row_stochastic(T: np.ndarray, p: int) -> bool:
    """T 1 = 1 over F_p: every row sums to 1 modulo p."""
    return bool(np.all(T.sum(axis=1) % p == 1))


def is_permutation(T: np.ndarray) -> bool:
    """T has only the entries 0 and 1, with exactly one 1 in every row and every column."""
    return bool(np.isin(T, (0, 1)).all() and np.all(T.sum(axis=0) == 1)
                and np.all(T.sum(axis=1) == 1))


def admissible_charpoly(N: int, p: int) -> list[int]:
    """Coefficients of (lambda - 1) lambda^{N-1} over F_p, highest power first."""
    return [1, (-1) % p] + [0] * (N - 1)


def is_admissible(E: np.ndarray, p: int) -> bool:
    """E is an admissible graph matrix: row-stochastic with the characteristic polynomial
    (lambda - 1) lambda^{N-1}, i.e. the eigenvalues 1, 0, ..., 0."""
    return is_row_stochastic(E, p) and charpoly_mod(E, p) == admissible_charpoly(E.shape[0], p)


# ---------------------------------------------------------------------------------------------------------- #
# CARDINALITIES
# ---------------------------------------------------------------------------------------------------------- #
# Exact sizes of the matrix sets, as Python integers (no overflow).
def card_GL(n: int, p: int) -> int:
    """|GL_{n,p}| = prod_{i=0}^{n-1} (p^n - p^i), the number of invertible n x n matrices."""
    return math.prod(p ** n - p ** i for i in range(n))


def card_G_RS(N: int, p: int) -> int:
    """|G^RS_{N,p}| = p^{N-1} |GL_{N-1,p}|, the number of invertible row-stochastic matrices."""
    return p ** (N - 1) * card_GL(N - 1, p)


def card_SAR(N: int, p: int) -> int:
    """|G^RS_{N,p} \\ P_N| = |G^RS_{N,p}| - N!, the number of matrices SAR can generate."""
    return card_G_RS(N, p) - math.factorial(N)


def card_UT(N: int, p: int) -> int:
    """|U^RS_{N,p}| = (p-1)^{N-1} p^{(N-1)(N-2)/2} - 1, the number of matrices UT can generate."""
    return (p - 1) ** (N - 1) * p ** ((N - 1) * (N - 2) // 2) - 1


def card_UBT(N: int, p: int, k: int) -> int:
    """|UB^RS_{N,p,k}|, the number of matrices UBT can generate with k blocks of size m = N/k:
    k-1 invertible diagonal blocks, an invertible row-stochastic last diagonal block, free blocks
    above the diagonal, the last block column fixed by the row sums, minus the (m!)^k block-diagonal
    permutation matrices."""
    m = N // k
    return (card_GL(m, p) ** (k - 1) * card_G_RS(m, p) * p ** ((k - 1) * (k - 2) * m * m // 2)
            * p ** ((k - 1) * m * (m - 1)) - math.factorial(m) ** k)


# ---------------------------------------------------------------------------------------------------------- #
# REPORT
# ---------------------------------------------------------------------------------------------------------- #
def section(title: str) -> None:
    print(f"\n=== {title} ===")


def matrix_rows(T: np.ndarray) -> list[str]:
    """Rows of a matrix as strings, e.g. ['[0 1 0]', '[2 0 1]']."""
    return ["[" + " ".join(str(int(v)) for v in row) + "]" for row in T]


def print_matrices(named: list[tuple[str, np.ndarray]], gap: int = 4) -> None:
    """Matrices printed side by side under their names, e.g. T and T^{-1} E_0 T."""
    blocks = [[name] + matrix_rows(M) for name, M in named]
    widths = [max(len(line) for line in block) for block in blocks]
    for r in range(max(len(block) for block in blocks)):
        print((" " * gap).join(f"{(block[r] if r < len(block) else ''):<{w}}"
                               for block, w in zip(blocks, widths)).rstrip())


# ---------------------------------------------------------------------------------------------------------- #
# PLOTTING
# ---------------------------------------------------------------------------------------------------------- #
# All text is set in Computer Modern, the LaTeX font, in one of two ways (USE_LATEX in main):
#   use_latex = True:  every label is typeset by LaTeX itself, exactly as in the paper
#                      (needs a TeX installation with the cm-super package, which the full
#                      MacTeX / TeX Live include; plotting takes a few seconds longer);
#   use_latex = False: matplotlib's own copy of Computer Modern (works without TeX).
PLOT_STYLE = {"font.family": "serif", "font.serif": ["cmr10"],  # Computer Modern Roman
              "mathtext.fontset": "cm",                         # Computer Modern in formulas
              "axes.formatter.use_mathtext": True,              # tick numbers in the same font
              "axes.unicode_minus": False,                      # cmr10 has no Unicode minus sign
              "text.usetex": False, "pdf.fonttype": 42, "ps.fonttype": 42}

LATEX_STYLE = {"text.usetex": True, "font.family": "serif",
               "font.serif": ["Computer Modern Roman"],
               "text.latex.preamble": r"\usepackage{amsmath,amssymb}"}


def set_plot_style(use_latex: bool) -> None:
    """Apply the plot style, typeset by LaTeX if asked for and a LaTeX installation exists."""
    matplotlib.rcParams.update(PLOT_STYLE)
    if use_latex:
        if shutil.which("latex") is None:
            raise RuntimeError("USE_LATEX = True needs a LaTeX installation (the 'latex' "
                               "command was not found); install one or set USE_LATEX = False")
        matplotlib.rcParams.update(LATEX_STYLE)
    logging.getLogger("fontTools").setLevel(logging.ERROR)  # hide harmless font-embedding notes


# The figures are drawn at the size they are printed in the paper: for N = 4, one column of the
# Automatica template, 3.31 in wide, with the fonts in points as they appear on paper. The look follows
# the TikZ graphs of the paper: white nodes, Stealth-like arrowheads, light boxes around the graphs.
FIG_WIDTH = 3.31                       # inches, one column of the Automatica template
FONTS = {"node": 8, "weight": 7}       # points: node numbers (\footnotesize), edge weights
INK = "black"
BOX_EDGE, BOX_FILL = "#a6a6a6", "#f2f2f2"  # TikZ black!35 and black!5, as in the paper's Fig. 2
NODE_RADIUS = 0.26                     # in units of the node layout (N <= 4: nodes 1 from the center)
LINE_WIDTH = 0.7                       # points, TikZ "semithick" is 0.6 pt
BEND = 0.18                            # curvature of the two edges between the same pair of nodes
LOOP_SPREAD = 0.45                     # radians between a self-loop's ends and its axis
LOOP_REACH = 0.50                      # how far the control points of a self-loop reach out of the node
HEAD_LENGTH, HEAD_WIDTH = 0.55, 0.22   # filled arrowhead, in units of ARROW_SCALE
ARROW_SCALE = 6.0                      # points
LIMIT = 1.50                           # least half-width of a panel, in units of the node layout
UNIT = FIG_WIDTH * 72 / 3 / (2 * LIMIT)  # points per unit of the node layout: N = 4 fills a third of
                                         # the column, larger graphs get larger panels at the same scale

# The weights are placed anew for every graph (place_labels). A weight is a number on a small patch
# of the panel color, which hides the line beneath it: it must not cover a node, an arrowhead, another
# weight or the panel border, and it should hide no line other than its own. An edge's weight prefers
# the middle of the edge (cost 0, up to about 1 at its ends, 0.5 more if shifted), a loop's weight
# the tip of the loop.
DIGIT_WIDTH = 0.50                     # width of a Computer Modern digit, in units of the font size
LINE_HEIGHT = 0.92                     # height of a line of text, in units of the font size
LABEL_PAD = 0.15                       # patch around the number, in units of the font size
EDGE_SPOTS = np.linspace(0.12, 0.88, 20)  # candidate positions along an edge, 0 at its tail, 1 at its head
EDGE_SHIFTS = (0.0, 0.5, -0.5)         # candidate shifts off the edge, in half label sizes (the edge
                                       # still runs through the label)
LOOP_TURNS = (0.0, 0.3, -0.3, 0.6, -0.6)  # candidate turns of a loop's weight around the node, radians
CLEARANCE = 0.02                       # free space around a weight, in units of the node layout
HIDING_COST = 100.0                    # cost per unit length of another line hidden under a weight
CROWDING_COST = 25.0                   # cost per unit length of another line closer than LINE_GAP
LINE_GAP = 0.06                        # how close another line may pass a weight without cost
BLOCKED = 1e3                          # cost of a forbidden position, used only if a weight has no other


def node_positions(N: int) -> np.ndarray:
    """Node centers on a regular polygon, node 1 at the upper left, numbered clockwise (for N = 4:
    1 upper left, 2 upper right, 3 lower right, 4 lower left). The polygon has radius 1 for N <= 4;
    for more nodes, it grows so that neighbors stay as far apart as for N = 4."""
    radius = max(1.0, math.sqrt(2) / (2 * math.sin(math.pi / N))) if N > 1 else 1.0
    angles = np.pi / 2 + np.pi / N - 2 * np.pi * np.arange(N) / N
    return radius * np.column_stack([np.cos(angles), np.sin(angles)])


def bezier(control: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Points at the parameters t in [0, 1] of the Bezier curve with the given control points."""
    t = np.asarray(t, dtype=float)[:, None]
    n = len(control) - 1
    return sum(math.comb(n, i) * (1 - t) ** (n - i) * t ** i * control[i] for i in range(n + 1))


def edge_curve(a: np.ndarray, b: np.ndarray, bend: float) -> np.ndarray:
    """Start, control and end point of the quadratic Bezier curve from the boundary of node a to the
    boundary of node b, bent to the left of the direction a -> b by `bend` times their distance
    (a straight line for bend = 0)."""
    d = b - a
    control = (a + b) / 2 + bend * np.array([-d[1], d[0]])
    start = a + NODE_RADIUS * (control - a) / np.linalg.norm(control - a)
    end = b + NODE_RADIUS * (control - b) / np.linalg.norm(control - b)
    return np.array([start, control, end])


def loop_curve(center: np.ndarray, direction: float) -> np.ndarray:
    """Control points of the cubic Bezier self-loop that leaves the node at the angle
    direction + LOOP_SPREAD and returns at direction - LOOP_SPREAD."""
    def ray(angle: float, length: float) -> np.ndarray:
        return center + length * np.array([np.cos(angle), np.sin(angle)])
    reach = NODE_RADIUS + LOOP_REACH
    return np.array([ray(direction + LOOP_SPREAD, NODE_RADIUS), ray(direction + 1.6 * LOOP_SPREAD, reach),
                     ray(direction - 1.6 * LOOP_SPREAD, reach), ray(direction - LOOP_SPREAD, NODE_RADIUS)])


def loop_label_spot(center: np.ndarray, direction: float) -> np.ndarray:
    """Point just beyond the tip of a self-loop pointing in the given direction."""
    return center + (NODE_RADIUS + 0.5 * LOOP_REACH + 0.2) * np.array([np.cos(direction),
                                                                         np.sin(direction)])


def label_size(text: str, scale: float) -> np.ndarray:
    """Width and height of a weight label with its patch, in units of the node layout (`scale` is the
    length of one point in these units)."""
    width = DIGIT_WIDTH * len(text) + 2 * LABEL_PAD
    return np.array([width, LINE_HEIGHT + 2 * LABEL_PAD]) * FONTS["weight"] * scale


def in_box(points: np.ndarray, center: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Which of the points lie in the box with the given center and size."""
    return np.all(np.abs(points - center) <= size / 2, axis=1)


def box_hits_circle(center: np.ndarray, size: np.ndarray, middle: np.ndarray, radius: float) -> bool:
    """Whether the box comes closer than CLEARANCE to the circle."""
    gap = np.maximum(np.abs(middle - center) - size / 2, 0)
    return bool(np.hypot(*gap) < radius + CLEARANCE)


def spacing(points: np.ndarray) -> float:
    """Mean distance between consecutive points of a line."""
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).mean())


def place_labels(sizes: list[np.ndarray], candidates: list[list[tuple[np.ndarray, float]]],
                 owners: list[int | None], lines: list[tuple[np.ndarray, np.ndarray]],
                 nodes: np.ndarray, middle: np.ndarray, bound: float) -> list[np.ndarray]:
    """Choose a position for every weight label among its candidates (position, cost).

    lines holds the points of every drawn edge and loop and of its arrowhead; owners[n] is the index
    of the line that label n belongs to (None for a loop, which its label must not cover). A position
    is forbidden if the label comes too close to a node, covers an arrowhead or crosses the panel
    border (at the distance bound from the panel's middle). Otherwise it costs, on top of its own
    cost, HIDING_COST per unit length of the other lines the label hides and CROWDING_COST per unit
    length of those passing closer than LINE_GAP. Two labels must not overlap. The labels with the
    fewest free positions are placed first; then each label moves to its best position given all
    the others, until none moves. A forbidden position or an overlap is used only if a label has no
    other choice."""
    options = []
    for size, own, spots in zip(sizes, owners, candidates):
        centers, costs = [], []
        for center, cost in spots:
            forbidden = (np.any(np.abs(center - middle) + size / 2 > bound)
                         or any(box_hits_circle(center, size, node, NODE_RADIUS) for node in nodes)
                         or any(in_box(head, center, size + 2 * CLEARANCE).any() for _, head in lines))
            others = [points for n, (points, _) in enumerate(lines) if n != own]
            hidden = sum(in_box(points, center, size).sum() * spacing(points) for points in others)
            near = sum(in_box(points, center, size + 2 * LINE_GAP).sum() * spacing(points)
                       for points in others) - hidden
            centers.append(center)
            costs.append(cost + HIDING_COST * hidden + CROWDING_COST * near + BLOCKED * forbidden)
        options.append((np.array(centers), np.array(costs)))

    def total(n: int, i: int, chosen: dict[int, int]) -> float:
        """Cost of label n at its candidate i, with BLOCKED for every label it overlaps."""
        center, size = options[n][0][i], sizes[n]
        overlaps = sum(np.all(np.abs(center - options[m][0][j]) < (size + sizes[m]) / 2 + CLEARANCE)
                       for m, j in chosen.items() if m != n)
        return options[n][1][i] + BLOCKED * overlaps

    chosen: dict[int, int] = {}
    while len(chosen) < len(sizes):
        free = {n: sum(total(n, i, chosen) < BLOCKED for i in range(len(options[n][1])))
                for n in range(len(sizes)) if n not in chosen}
        n = min(free, key=free.get)
        chosen[n] = min(range(len(options[n][1])), key=lambda i: total(n, i, chosen))
    for _ in range(10):
        moved = False
        for n in range(len(sizes)):
            i = min(range(len(options[n][1])), key=lambda i: total(n, i, chosen))
            if total(n, i, chosen) < total(n, chosen[n], chosen):
                chosen[n], moved = i, True
        if not moved:
            break
    return [options[n][0][chosen[n]] for n in range(len(sizes))]


def panel_frame(N: int) -> tuple[np.ndarray, float]:
    """Middle and half-width of the square panel, at least LIMIT, around the nodes, the loops and
    the loop weights of N nodes drawn at the scale UNIT."""
    half = label_size("00", 1 / UNIT) / 2
    points = []
    for center in node_positions(N):
        direction = float(np.arctan2(center[1], center[0]))
        points.extend(bezier(loop_curve(center, direction), np.linspace(0, 1, 30)))
        spot = loop_label_spot(center, direction)
        points.extend([spot - half, spot + half])
    low, high = np.min(points, axis=0), np.max(points, axis=0)
    return (low + high) / 2, max(LIMIT, float(np.max(high - low)) / 2 + 0.06 + 2 * CLEARANCE)


def draw_graph(ax: plt.Axes, E: np.ndarray) -> None:
    """Directed graph of the matrix E in a light box: e_ij != 0 is an arrow from node j to node i,
    labelled with the weight e_ij. Single edges are straight, pairs of opposite edges are bent apart,
    self-loops point away from the center. The weights are placed for each graph by place_labels."""
    N = E.shape[0]
    pos = node_positions(N)
    middle, limit = panel_frame(N)
    scale = 2 * limit / (ax.bbox.width * 72 / ax.figure.dpi)  # one point in units of the node layout
    head = HEAD_LENGTH * ARROW_SCALE * scale    # arrowhead length in units of the node layout
    ax.add_patch(FancyBboxPatch(middle - limit + 0.06, 2 * limit - 0.12, 2 * limit - 0.12,
                                boxstyle="round,pad=0,rounding_size=0.22", linewidth=0.6,
                                linestyle=(0, (3, 2)), edgecolor=BOX_EDGE, facecolor=BOX_FILL,
                                zorder=0))
    lines, texts, sizes, candidates, owners, entries = [], [], [], [], [], []
    for i in range(N):
        for j in range(N):
            if E[i, j] == 0:
                continue
            text = str(int(E[i, j]))
            size = label_size(text, scale)
            if i == j:  # self-loop, pointing away from the center
                direction = float(np.arctan2(pos[i][1], pos[i][0]))
                control = loop_curve(pos[i], direction)
                path = Path(control, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
                spots = [(loop_label_spot(pos[i], direction + turn), abs(turn) / max(LOOP_TURNS))
                         for turn in LOOP_TURNS]
                owner = None
            else:  # arrow from j to i, bent only if the opposite arrow exists as well
                control = edge_curve(pos[j], pos[i], BEND if E[j, i] else 0.0)
                path = Path(control, [Path.MOVETO, Path.CURVE3, Path.CURVE3])
                points = bezier(control, EDGE_SPOTS)
                tangents = bezier(np.diff(control, axis=0), EDGE_SPOTS)  # derivative, up to a factor 2
                normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)
                spots = [(point + shift * np.abs(normal) @ (size / 2) * normal,
                          abs(t - 0.5) / 0.3 + abs(shift))
                         for point, normal, t in zip(points, normals, EDGE_SPOTS) for shift in EDGE_SHIFTS]
                owner = len(lines)
            points = bezier(control, np.linspace(0, 1, 60))
            from_head = np.concatenate([np.cumsum(np.linalg.norm(np.diff(points, axis=0),
                                                                 axis=1)[::-1])[::-1], [0.0]])
            lines.append((points, points[from_head <= head]))
            texts.append(text)
            entries.append(f"e_{i + 1}{j + 1}")
            sizes.append(size)
            candidates.append(spots)
            owners.append(owner)
            ax.add_patch(FancyArrowPatch(path=path, arrowstyle=f"-|>,head_length={HEAD_LENGTH},"
                                         f"head_width={HEAD_WIDTH}", mutation_scale=ARROW_SCALE,
                                         linewidth=LINE_WIDTH, color=INK, shrinkA=0, shrinkB=0,
                                         zorder=2))
    spots = place_labels(sizes, candidates, owners, lines, pos, middle, limit - 0.06)
    for text, at, entry in zip(texts, spots, entries):
        ax.text(*at, text, fontsize=FONTS["weight"], ha="center", va="center", color=INK, zorder=3,
                bbox=dict(boxstyle=f"round,pad={LABEL_PAD}", facecolor=BOX_FILL, edgecolor="none"),
                gid=entry)  # the matrix entry, kept as the label's id in SVG output
    for n, (x, y) in enumerate(pos, start=1):
        ax.add_patch(Circle((x, y), NODE_RADIUS, facecolor="white", edgecolor=INK,
                            linewidth=LINE_WIDTH, zorder=4))
        ax.text(x, y, str(n), fontsize=FONTS["node"], ha="center", va="center", color=INK,
                zorder=5)
    ax.set_xlim(middle[0] - limit, middle[0] + limit)
    ax.set_ylim(middle[1] - limit, middle[1] + limit)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_topologies(matrices: list[np.ndarray], columns: int = 3) -> plt.Figure:
    """Grid of directed graphs, one per matrix: one column of the paper wide for N = 4, wider for
    larger N, at the same scale."""
    rows = -(-len(matrices) // columns)  # ceiling division
    panel = 2 * panel_frame(matrices[0].shape[0])[1] * UNIT / 72  # inches
    fig, axes = plt.subplots(rows, columns, figsize=(columns * panel, rows * panel),
                             gridspec_kw=dict(left=0, right=1, bottom=0, top=1, wspace=0.03,
                                              hspace=0.03), squeeze=False)
    for ax, E in zip(axes.flat, matrices):
        draw_graph(ax, E)
    for ax in axes.flat[len(matrices):]:
        ax.axis("off")
    return fig
