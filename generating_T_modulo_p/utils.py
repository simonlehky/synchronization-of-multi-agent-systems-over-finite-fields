# ============================================================================================================
#  Project      : CONSENSUS AND SYNCHRONIZATION OF MULTI-AGENT SYSTEMS OVER FINITE FIELDS
#  File         : utils.py
#  Description  : General tools for generating_T_modulo_p.py and density_plot.py: linear algebra
#                 over F_p, matrix checks, sizes of the matrix sets, printed report, plot style.
#  Authors      : Kristian Hengster-Movric, Simon Lehky, Farnaz Adib Yaghmaie
#  Copyright    : (c) 2026 Farnaz Adib Yaghmaie / Linkoping University
#                 (c) 2026 Simon Lehky / Czech Technical University in Prague
#  Year         : 2026
#  Repository   : https://github.com/simonlehky/synchronization-of-multi-agent-systems-over-finite-fields
#  License      : Czech Technical University in Prague, Linkoping University,
# ============================================================================================================

"""General tools for generating_T_modulo_p.py and density_plot.py (the generation methods
themselves are in generating_T_modulo_p.py, the plots in density_plot.py).

Sections:
    LINEAR ALGEBRA   modular inverse, rank and determinant over F_p
    MATRIX CHECKS    row-stochastic, permutation and identity matrices
    CARDINALITIES    sizes of the matrix sets and the densities derived from them
    REPORT           printed output
    PLOTTING         plot style

Notation, as in the paper:
    M^RS_{N,p}   row-stochastic N x N matrices over F_p, T 1 = 1
    G^RS_{N,p}   invertible matrices in M^RS_{N,p}, a group under multiplication
    P_N          N x N permutation matrices, a subgroup of G^RS_{N,p}
    U^RS_{N,p}   upper triangular matrices in G^RS_{N,p} other than I_N, the only triangular
                 permutation matrix

All arithmetic is integer arithmetic modulo the prime p.
"""

from __future__ import annotations  # allows "int | None" type hints on Python < 3.10

import logging
import math
import shutil

import matplotlib
import numpy as np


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


def rank_mod(M: np.ndarray, p: int) -> int:
    """Rank of M over F_p."""
    return gaussian_elimination(M, p)[1]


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


def is_identity(T: np.ndarray) -> bool:
    return bool(np.array_equal(T, np.eye(T.shape[0], dtype=T.dtype)))


# ---------------------------------------------------------------------------------------------------------- #
# CARDINALITIES
# ---------------------------------------------------------------------------------------------------------- #
# Exact sizes of the matrix sets, as Python integers (no overflow); the densities are their
# ratios, rounded to floats only at the end.
def card_GL(n: int, p: int) -> int:
    """|GL_{n,p}| = prod_{i=0}^{n-1} (p^n - p^i), the number of invertible n x n matrices."""
    return math.prod(p ** n - p ** i for i in range(n))


def card_M_RS(N: int, p: int) -> int:
    """|M^RS_{N,p}| = p^{N(N-1)}: N-1 free entries in each row, the last one fixed by T 1 = 1."""
    return p ** (N * (N - 1))


def card_G_RS(N: int, p: int) -> int:
    """|G^RS_{N,p}| = p^{N-1} |GL_{N-1,p}|, see the invertible block method."""
    return p ** (N - 1) * card_GL(N - 1, p)


def card_P(N: int) -> int:
    """|P_N| = N!, the number of permutation matrices."""
    return math.factorial(N)


def card_U_RS(N: int, p: int) -> int:
    """|U^RS_{N,p}| = (p-1)^{N-1} p^{(N-1)(N-2)/2} - 1: N-1 nonzero diagonal entries,
    (N-1)(N-2)/2 free entries above them, the last column fixed by T 1 = 1, without I_N."""
    return (p - 1) ** (N - 1) * p ** ((N - 1) * (N - 2) // 2) - 1


def delta_RS(N: int, p: int) -> float:
    """delta^RS_{N,p} = (|G^RS_{N,p}| - N!) / |M^RS_{N,p}|: probability that a uniformly random
    row-stochastic matrix is invertible and not a permutation matrix (one SAR trial succeeds)."""
    return (card_G_RS(N, p) - card_P(N)) / card_M_RS(N, p)


def delta_URS(N: int, p: int) -> float:
    """delta^URS_{N,p} = |U^RS_{N,p}| / (|G^RS_{N,p}| - N!): share of the upper triangular matrices
    among the invertible row-stochastic non-permutation matrices (0 if both sets are empty,
    which happens only for N = 2, p = 2)."""
    total = card_G_RS(N, p) - card_P(N)
    return card_U_RS(N, p) / total if total else 0.0


# ---------------------------------------------------------------------------------------------------------- #
# REPORT
# ---------------------------------------------------------------------------------------------------------- #
def section(title: str) -> None:
    print(f"\n=== {title} ===")


def print_matrix(name: str, T: np.ndarray) -> None:
    """Matrix printed under its name, one row per line."""
    print(f"{name} =")
    print(np.array2string(T, separator=" "))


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
