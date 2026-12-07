# ============================================================================================================
#  Project      : CONSENSUS AND SYNCHRONIZATION OF MULTI-AGENT SYSTEMS OVER FINITE FIELDS
#  File         : generating_T_modulo_p.py
#  Description  : Generation of uniformly random invertible row-stochastic matrices T over the
#                 finite field F_p by sampling and rejection, the invertible block method and the
#                 triangular form; checks the generated matrices and counts the distinct ones.
#  Authors      : Kristian Hengster-Movric, Simon Lehky, Farnaz Adib Yaghmaie
#  Copyright    : (c) 2026 Farnaz Adib Yaghmaie / Linkoping University
#                 (c) 2026 Simon Lehky / Czech Technical University in Prague
#  Year         : 2026
#  Repository   : https://github.com/simonlehky/synchronization-of-multi-agent-systems-over-finite-fields
#  License      : Czech Technical University in Prague, Linkoping University,
# ============================================================================================================

"""Generation of uniformly random invertible row-stochastic matrices T over the finite field F_p.

A matrix T in F_p^{N x N} is row-stochastic (RS) if T 1 = 1. The invertible RS matrices form the
group G^RS_{N,p}, which contains the N! permutation matrices P_N. In the paper, the similarity
transformation T^{-1} E T with T in G^RS_{N,p} turns an admissible graph matrix E (row-stochastic
with the eigenvalues 1, 0, ..., 0) into another admissible graph matrix. A permutation matrix only
relabels the nodes, so the methods exclude the permutation matrices, as in the paper.

Methods (METHOD at the bottom of this file):
    SAR  sampling and rejection: T uniform in M^RS_{N,p}, redrawn while it is singular or a
         permutation matrix; uniform over G^RS_{N,p} \\ P_N, about 1/delta^RS_{N,p} trials
    IB   invertible block: T = Q S Q^{-1} with S = [S_{N-1} 0; c^T 1], S_{N-1} invertible and
         built row by row, c free; T is invertible and row-stochastic by construction, uniform
         over G^RS_{N,p} \\ P_N
    UT   upper triangular form: nonzero diagonal, free entries above it, the last column fixed by
         T 1 = 1; invertible by construction, uniform over U^RS_{N,p}
    LT   lower triangular form: the UT matrix with its rows and columns reversed, so the first
         column is the one fixed by T 1 = 1

A run checks the settings, prints the sizes of the matrix sets, generates NUM_SAMPLES matrices,
checks each of them and counts the distinct ones: once the samples outnumber the target set
several times, every matrix of the set appears, about equally often. This file holds the
methods; utils.py holds the general tools (F_p linear algebra, sizes of the sets, plot style).
"""

from __future__ import annotations  # allows "int | None" type hints on Python < 3.10

from collections import Counter

import numpy as np

from utils import (card_G_RS, card_M_RS, card_P, card_U_RS, det_mod, is_identity, is_permutation,
                   is_prime, is_row_stochastic, print_matrix, rank_mod, section)

MAX_TRIALS = 10_000  # draws per matrix (or per row of S_{N-1}) before giving up


# ---------------------------------------------------------------------------------------------------------- #
# SAMPLING AND REJECTION (SAR)
# ---------------------------------------------------------------------------------------------------------- #
def random_row_stochastic(N: int, p: int, rng: np.random.Generator) -> np.ndarray:
    """Uniformly random T in M^RS_{N,p}: the first N-1 entries of every row are uniform in F_p,
    the last one is fixed by the row sum, T_{i,N} = 1 - sum_{j<N} T_{i,j}."""
    T = np.empty((N, N), dtype=np.int64)
    T[:, :N - 1] = rng.integers(0, p, size=(N, N - 1))
    T[:, N - 1] = (1 - T[:, :N - 1].sum(axis=1)) % p
    return T


def sampling_and_rejection(N: int, p: int, rng: np.random.Generator,
                           exclude_permutations: bool = True) -> tuple[np.ndarray, int]:
    """Matrix T uniform in G^RS_{N,p} \\ P_N (in G^RS_{N,p} if permutations are not excluded)
    and the number of trials it took.

    T is drawn uniformly from M^RS_{N,p} until it is invertible (det(T) != 0) and not a
    permutation matrix. A trial succeeds with the probability delta^RS_{N,p}.
    """
    for trial in range(1, MAX_TRIALS + 1):
        T = random_row_stochastic(N, p, rng)
        if det_mod(T, p) != 0 and not (exclude_permutations and is_permutation(T)):
            return T, trial
    raise RuntimeError(f"SAR: no matrix accepted in {MAX_TRIALS} trials")


# ---------------------------------------------------------------------------------------------------------- #
# INVERTIBLE BLOCK (IB)
# ---------------------------------------------------------------------------------------------------------- #
def random_invertible(n: int, p: int, rng: np.random.Generator) -> np.ndarray:
    """Uniformly random matrix in GL_{n,p}, built row by row: row i is drawn uniformly until it is
    linearly independent of rows 1, ..., i-1, i.e. until the rank grows to i."""
    S = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        for _ in range(MAX_TRIALS):
            S[i] = rng.integers(0, p, size=n)
            if rank_mod(S[:i + 1], p) == i + 1:
                break
        else:
            raise RuntimeError(f"IB: no row {i + 1} independent of the previous ones "
                               f"in {MAX_TRIALS} trials")
    return S


def transformation_Q(N: int, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Q = [I_{N-1} 1; 0 1] and its inverse Q^{-1} = [I_{N-1} -1; 0 1] over F_p.

    Q e_N = 1, so Q S Q^{-1} 1 = Q S e_N: if S fixes e_N, then Q S Q^{-1} is row-stochastic.
    """
    Q = np.eye(N, dtype=np.int64)
    Q[:N - 1, N - 1] = 1
    Q_inv = np.eye(N, dtype=np.int64)
    Q_inv[:N - 1, N - 1] = p - 1  # -1 modulo p
    return Q, Q_inv


def invertible_block(N: int, p: int, rng: np.random.Generator,
                     exclude_permutations: bool = True) -> tuple[np.ndarray, int]:
    """Matrix T uniform in G^RS_{N,p} \\ P_N (in G^RS_{N,p} if permutations are not excluded)
    and the number of trials it took.

    S = [S_{N-1} 0; c^T 1] with S_{N-1} uniform in GL_{N-1,p} and c uniform in F_p^{N-1} is
    invertible and fixes e_N, so T = Q S Q^{-1} is invertible and row-stochastic. The map
    S -> Q S Q^{-1} is a bijection onto G^RS_{N,p}, hence |G^RS_{N,p}| = p^{N-1} |GL_{N-1,p}| and
    T is uniform. T is redrawn only if it is a permutation matrix.
    """
    Q, Q_inv = transformation_Q(N, p)
    for trial in range(1, MAX_TRIALS + 1):
        S = np.zeros((N, N), dtype=np.int64)
        S[:N - 1, :N - 1] = random_invertible(N - 1, p, rng)  # invertible block S_{N-1}
        S[N - 1, :N - 1] = rng.integers(0, p, size=N - 1)     # free row c^T
        S[N - 1, N - 1] = 1                                   # S e_N = e_N
        T = (Q @ S @ Q_inv) % p
        if not (exclude_permutations and is_permutation(T)):
            return T, trial
    raise RuntimeError(f"IB: only permutation matrices in {MAX_TRIALS} trials")


# ---------------------------------------------------------------------------------------------------------- #
# TRIANGULAR FORM (UT, LT)
# ---------------------------------------------------------------------------------------------------------- #
def upper_triangular(N: int, p: int, rng: np.random.Generator,
                     exclude_permutations: bool = True) -> tuple[np.ndarray, int]:
    """Upper triangular T uniform in U^RS_{N,p} (with I_N if permutations are not excluded) and
    the number of trials it took.

    The diagonal entries T_{i,i}, i < N, are uniform in F_p \\ {0} and the entries above them in
    the first N-1 columns uniform in F_p; the last column is fixed by the row sums and T_{N,N} = 1.
    A triangular matrix with a nonzero diagonal is invertible, so no determinant is needed.
    I_N, the only triangular permutation matrix, is redrawn.
    """
    rows, cols = np.triu_indices(N - 1, k=1)  # entries above the diagonal in the first N-1 columns
    for trial in range(1, MAX_TRIALS + 1):
        T = np.zeros((N, N), dtype=np.int64)
        T[np.arange(N - 1), np.arange(N - 1)] = rng.integers(1, p, size=N - 1)  # nonzero diagonal
        T[rows, cols] = rng.integers(0, p, size=rows.size)
        T[:N - 1, N - 1] = (1 - T[:N - 1, :N - 1].sum(axis=1)) % p  # last column: T 1 = 1
        T[N - 1, N - 1] = 1
        if not (exclude_permutations and is_identity(T)):
            return T, trial
    raise RuntimeError(f"UT: only the identity in {MAX_TRIALS} trials")


def lower_triangular(N: int, p: int, rng: np.random.Generator,
                     exclude_permutations: bool = True) -> tuple[np.ndarray, int]:
    """Lower triangular counterpart of upper_triangular(): the UT matrix with its rows and columns
    in reverse order. Reversing both keeps the row sums and the determinant up to its sign, so T is
    row-stochastic and invertible, with T_{1,1} = 1 and the first column fixed by T 1 = 1."""
    T, trials = upper_triangular(N, p, rng, exclude_permutations)
    return T[::-1, ::-1].copy(), trials


# ---------------------------------------------------------------------------------------------------------- #
# METHODS AND TARGET SETS
# ---------------------------------------------------------------------------------------------------------- #
METHODS = {"SAR": sampling_and_rejection, "IB": invertible_block,
           "UT": upper_triangular, "LT": lower_triangular}
METHOD_NAMES = {"SAR": "sampling and rejection", "IB": "invertible block",
                "UT": "upper triangular form", "LT": "lower triangular form"}


def target_set(method: str, N: int, p: int, exclude_permutations: bool) -> tuple[str, int, int]:
    """Name and size of the set the method samples uniformly, and the size of the set each trial
    draws from (a trial is accepted if its matrix lies in the target set)."""
    if method in ("SAR", "IB"):
        size = card_G_RS(N, p) - (card_P(N) if exclude_permutations else 0)
        name = "G^RS_{N,p} \\ P_N" if exclude_permutations else "G^RS_{N,p}"
        drawn_from = card_M_RS(N, p) if method == "SAR" else card_G_RS(N, p)
    else:
        size = card_U_RS(N, p) + (0 if exclude_permutations else 1)
        name = "U^RS_{N,p}" if exclude_permutations else "U^RS_{N,p} and I_N"
        if method == "LT":
            name = f"lower triangular counterpart of {name}"
        drawn_from = card_U_RS(N, p) + 1
    return name, size, drawn_from


# ---------------------------------------------------------------------------------------------------------- #
# ONE RUN
# ---------------------------------------------------------------------------------------------------------- #
def run(method: str, N: int, p: int, num_samples: int, seed: int,
        exclude_permutations: bool) -> Counter:
    """Generate num_samples matrices with the given method, check them and print a report;
    return how often each distinct matrix occurred."""
    generate = METHODS[method]
    name, size, drawn_from = target_set(method, N, p, exclude_permutations)

    # 1) sizes of the matrix sets
    section(f"{method} | {METHOD_NAMES[method].capitalize()}, N = {N}, p = {p}")
    width = len(str(card_M_RS(N, p)))  # the largest of the three sizes
    print(f"|M^RS_{{N,p}}| = {card_M_RS(N, p):>{width}}   (row-stochastic)")
    print(f"|G^RS_{{N,p}}| = {card_G_RS(N, p):>{width}}   (invertible row-stochastic, "
          f"with N! = {card_P(N)} permutation matrices)")
    print(f"|U^RS_{{N,p}}| = {card_U_RS(N, p):>{width}}   (upper triangular invertible "
          f"row-stochastic, without I_N)")
    print(f"target set: {name}, {size} matri{'x' if size == 1 else 'ces'}")
    print(f"acceptance probability per trial: {size / drawn_from:.4f}   "
          f"(on average {drawn_from / size:.2f} trials per matrix)")

    # 2) generation, each matrix checked
    rng = np.random.default_rng(seed)
    counts, trials = Counter(), 0
    n_rs = n_invertible = n_permutation = n_triangular = 0
    for k in range(num_samples):
        T, t = generate(N, p, rng, exclude_permutations)
        trials += t
        counts[T.tobytes()] += 1
        n_rs += is_row_stochastic(T, p)
        n_invertible += det_mod(T, p) != 0
        n_permutation += is_permutation(T)
        # triangular shape, reported for UT and LT
        n_triangular += not (np.triu(T, 1) if method == "LT" else np.tril(T, -1)).any()
        if k == 0:
            section(f"{method} | First matrix (seed {seed})")
            print_matrix("T", T)
            print(f"T 1 = 1: {is_row_stochastic(T, p)}   det(T) = {det_mod(T, p)}   "
                  f"permutation matrix: {is_permutation(T)}")

    # 3) summary of all generated matrices
    section(f"{method} | {num_samples} matrices")
    print(f"row-stochastic:          {n_rs} of {num_samples}")
    print(f"invertible:              {n_invertible} of {num_samples}")
    print(f"permutation matrices:    {n_permutation}")
    if method in ("UT", "LT"):
        print(f"{'lower' if method == 'LT' else 'upper'} triangular:        "
              f"{n_triangular} of {num_samples}")
    print(f"trials per matrix:       {trials / num_samples:.2f} on average "
          f"(expected {drawn_from / size:.2f})")
    print(f"distinct matrices:       {len(counts)} of {size} in the target set")
    occurrences = np.array(list(counts.values()))
    print(f"occurrences per matrix:  min {occurrences.min()}, mean {occurrences.mean():.1f}, "
          f"max {occurrences.max()}")
    return counts


def main(method: str, N: int, p: int, num_samples: int, seed: int,
         exclude_permutations: bool) -> None:
    """Check the settings and generate the matrices."""
    if method not in METHODS:
        raise ValueError(f"method '{method}' unknown; available: {list(METHODS)}")
    if not is_prime(p):
        raise ValueError(f"p = {p} is not a prime")
    if N < 1 or num_samples < 1:
        raise ValueError("N and NUM_SAMPLES must be at least 1")
    name, size, _ = target_set(method, N, p, exclude_permutations)
    if size == 0:
        raise ValueError(f"the target set {name} is empty for N = {N}, p = {p}, so {method} "
                         f"can never return a matrix (all candidates are permutation matrices "
                         f"or singular); set EXCLUDE_PERMUTATIONS = False to include them")
    run(method, N, p, num_samples, seed, exclude_permutations)


if __name__ == "__main__":
    # "SAR": sampling and rejection; "IB": invertible block; "UT", "LT": upper, lower triangular
    METHOD = "SAR"
    # matrix dimension N and field characteristic p (a prime)
    N = 3
    P = 3
    # number of generated matrices; several times the size of the target set to find all of them
    NUM_SAMPLES = 10_000
    # seed of the random generator (fixed for reproducible runs)
    SEED = 1
    # True: no permutation matrices (UT, LT: no I_N), as in the paper; False: all of G^RS_{N,p}
    EXCLUDE_PERMUTATIONS = True
    main(METHOD, N, P, NUM_SAMPLES, SEED, EXCLUDE_PERMUTATIONS)
