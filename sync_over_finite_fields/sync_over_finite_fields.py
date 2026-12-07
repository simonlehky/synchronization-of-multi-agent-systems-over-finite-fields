# ============================================================================================================
#  Project      : CONSENSUS AND SYNCHRONIZATION OF MULTI-AGENT SYSTEMS OVER FINITE FIELDS
#  File         : sync_over_finite_fields.py
#  Description  : Leaderless synchronization and pinning control of identical linear agents over
#                 the finite field F_p: checks the conditions, simulates the network, analyses
#                 the result, saves the data and plots it.
#  Authors      : Kristian Hengster-Movric, Simon Lehky, Farnaz Adib Yaghmaie
#  Copyright    : (c) 2026 Simon Lehky / Czech Technical University in Prague
#  Year         : 2026
#  Repository   : https://github.com/simonlehky/synchronization-of-multi-agent-systems-over-finite-fields
#  License      : Czech Technical University in Prague, Linkoping University,
# ============================================================================================================

"""Synchronization of identical linear agents over the finite field F_p, leaderless or with a leader.

Leaderless: each agent i has a state x_i(k) in F_p^n and runs the distributed protocol

    u_i(k)   = -K * sum_j L[i, j] x_j(k)
    x_i(k+1) = A x_i(k) + B u_i(k)

where E is the graph matrix (row-stochastic over F_p) and L = I - E is the graph Laplacian.
If E has the eigenvalues (1, 0, ..., 0), its left eigenvector w for the eigenvalue 1 satisfies
w^T 1 != 0, and A - BK is nilpotent, then all agents reach the common trajectory

    alpha(k) = sum_i w_i x_i(k),    alpha(k+1) = A alpha(k)

after finitely many steps.

Pinning control: N followers on a nilpotent graph E and a leader x_0(k+1) = A x_0(k), which
follower i receives with the pinning gain g_i (E + G row-stochastic, G = diag(g_1, ..., g_N)).
This is the same protocol on the augmented graph with the leader as node N+1,

    E_aug = [ E  G 1 ]    so that  u_i(k) = -K ( sum_j L[i, j] x_j(k) - g_i x_0(k) ),  u_0(k) = 0.
            [ 0    1 ]

E_aug satisfies the conditions above with w = e_(N+1), so alpha(k) = x_0(k): all followers reach
the leader. The leader is called agent 0 in the report and in the figures.

The systems are defined in systems_leaderless.yaml and systems_pinning.yaml; the settings are at
the bottom of this file. A run checks the assumptions, simulates the network, analyses the result,
saves it to data/<name>.npz and, if PLOT is True, plots the saved data to fig/. This file holds
the method itself (network model, protocol, analysis); utils.py holds the general tools (F_p
linear algebra, loading and saving, printing, plotting). All arithmetic is integer arithmetic
modulo p.
"""

from __future__ import annotations  # allows "int | None" type hints on Python < 3.10

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from utils import (Results, System, charpoly_mod, check_line_style, load_results, load_system,
                   nilpotency_index, plot_results, poly_str, print_trajectories, save_results,
                   section, set_plot_style)

HERE = Path(__file__).parent
SYSTEMS_FILES = {"leaderless": HERE / "systems_leaderless.yaml",  # graph matrix E
                 "pinning": HERE / "systems_pinning.yaml"}        # follower graph E, pinning gains G
DATA_DIR = HERE / "data"  # saved results, one .npz file per system
FIG_DIR = HERE / "fig"    # figures, two PDF files per system


# ---------------------------------------------------------------------------------------------------------- #
# NETWORK MODEL
# ---------------------------------------------------------------------------------------------------------- #
def laplacian(E: np.ndarray, p: int) -> np.ndarray:
    """Graph Laplacian L = I - E over F_p (every row sums to zero)."""
    return (np.eye(E.shape[0], dtype=int) - E) % p


def check_assumptions(A: np.ndarray, B: np.ndarray, K: np.ndarray, E: np.ndarray, p: int) -> None:
    """Raise ValueError unless E and the closed loop A - BK have the required structure.

    The remaining condition, w^T 1 != 0, is checked in consensus_weights().
    """
    N = E.shape[0]
    ones = np.ones(N, dtype=int)
    if not np.array_equal((E @ ones) % p, ones):
        raise ValueError("E is not row-stochastic over F_p")
    if charpoly_mod(E, p) != [1, (-1) % p] + [0] * (N - 1):
        raise ValueError("E does not have the eigenvalues (1, 0, ..., 0)")
    if nilpotency_index((A - B @ K) % p, p) is None:
        raise ValueError("A - BK is not nilpotent")


def check_pinning(E: np.ndarray, G: np.ndarray, p: int) -> None:
    """Raise ValueError unless the follower graph E is nilpotent and E + G is row-stochastic."""
    ones = np.ones(E.shape[0], dtype=int)
    if nilpotency_index(E, p) is None:
        raise ValueError("the follower graph E is not nilpotent")
    if not np.array_equal(((E + G) @ ones) % p, ones):
        raise ValueError("E + G is not row-stochastic over F_p")


def pinning_graph(E: np.ndarray, G: np.ndarray, p: int) -> np.ndarray:
    """Augmented graph matrix [[E, G 1], [0, 1]] with the leader as node N+1.

    Follower i receives from the leader with the weight g_i. The leader receives only from
    itself, so its row of the Laplacian is zero: u_0 = 0 and x_0(k+1) = A x_0(k).
    """
    N = E.shape[0]
    E_aug = np.zeros((N + 1, N + 1), dtype=int)
    E_aug[:N, :N] = E
    E_aug[:N, N] = np.diag(G)
    E_aug[N, N] = 1
    return E_aug % p


def consensus_weights(E: np.ndarray, p: int) -> tuple[np.ndarray, int]:
    """Normalized left eigenvector w of E (w^T E = w^T, w^T 1 = 1) and the step nu.

    Row i of E^k holds the weights with which agent i combines the initial values after k
    steps of x(k+1) = E x(k). Once all rows coincide (at k = nu <= N - 1), every agent holds
    the same combination, and the common row is w^T.
    """
    N = E.shape[0]
    Ek, nu = E % p, 1
    while not (Ek == Ek[0]).all():
        if nu == N - 1:
            raise ValueError("rows of E^(N-1) differ: no consensus weights with w^T 1 != 0")
        Ek = (Ek @ E) % p
        nu += 1
    return Ek[0].copy(), nu


def closed_loop_matrix(A: np.ndarray, B: np.ndarray, K: np.ndarray, L: np.ndarray,
                       p: int) -> np.ndarray:
    """Matrix of the stacked state x = [x_1; ...; x_N]: x(k+1) = (I_N (x) A - L (x) BK) x(k)."""
    N = L.shape[0]
    return (np.kron(np.eye(N, dtype=int), A) - np.kron(L, B @ K)) % p


# ---------------------------------------------------------------------------------------------------------- #
# SIMULATION
# ---------------------------------------------------------------------------------------------------------- #
def random_initial_state(w: np.ndarray, n: int, p: int, rng: np.random.Generator) -> np.ndarray:
    """Random states (row i = x_i(0)), redrawn until alpha(0) = w^T X0 is nonzero."""
    N = w.size
    while True:
        X0 = rng.integers(0, p, size=(N, n))  # entries uniform in {0, ..., p-1}
        if ((w @ X0) % p).any():
            return X0


def simulate(A: np.ndarray, B: np.ndarray, K: np.ndarray, L: np.ndarray, X0: np.ndarray,
             k_max: int, p: int) -> np.ndarray:
    """Run the distributed protocol for k_max steps; X[k, i] is the state of agent i at step k.

    Each agent only uses its own state and the states of its neighbours (L[i, j] != 0).
    """
    N, n = X0.shape
    X = np.zeros((k_max + 1, N, n), dtype=int)
    X[0] = X0
    for k in range(k_max):
        for i in range(N):
            z_i = (L[i] @ X[k]) % p                    # local disagreement of agent i
            u_i = (-K @ z_i) % p                       # control input of agent i
            X[k + 1, i] = (A @ X[k, i] + B @ u_i) % p  # agent dynamics
    return X


def check_against_stacked_model(M_cl: np.ndarray, X: np.ndarray, p: int) -> None:
    """Raise RuntimeError if the agent-wise run differs from the stacked closed-loop model."""
    x = X[0].reshape(-1)  # stacked state [x_1; ...; x_N]
    for k in range(1, X.shape[0]):
        x = (M_cl @ x) % p
        if not np.array_equal(x, X[k].reshape(-1)):
            raise RuntimeError(f"agent-wise and stacked simulations differ at k = {k}")


# ---------------------------------------------------------------------------------------------------------- #
# ANALYSIS
# ---------------------------------------------------------------------------------------------------------- #
def sync_error(X: np.ndarray, w: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Common trajectory alpha(k) = sum_i w_i x_i(k) and errors eps_i(k) = x_i(k) - alpha(k)."""
    alpha = (w @ X) % p                 # shape (k_max + 1, n)
    eps = (X - alpha[:, None, :]) % p   # shape (k_max + 1, N, n)
    return alpha, eps


def sync_step(err: np.ndarray) -> int | None:
    """First step from which the error stays zero, or None if that is not within the run."""
    nonzero = np.flatnonzero(err)
    if nonzero.size == 0:
        return 0
    k = int(nonzero[-1]) + 1
    return k if k < err.size else None


def orbit_period(A: np.ndarray, a0: np.ndarray, p: int) -> int | None:
    """Smallest T > 0 with A^T a0 = a0, or None if the orbit never returns (A singular)."""
    a = a0.copy()
    for T in range(1, p ** a0.size + 1):  # F_p^n has p^n elements, so this bound suffices
        a = (A @ a) % p
        if np.array_equal(a, a0):
            return T
    return None


def worst_case_sync_steps(M_cl: np.ndarray, w: np.ndarray, n: int, p: int) -> int:
    """Smallest k after which the error is zero for EVERY initial state.

    The stacked error is eps(k) = M_cl^k Pr x(0) with the projection Pr = (I - 1 w^T) (x) I_n,
    because Pr commutes with M_cl. So it suffices to find the smallest k with M_cl^k Pr = 0.
    """
    N = w.size
    Pr = np.kron((np.eye(N, dtype=int) - np.outer(np.ones(N, dtype=int), w)) % p,
                 np.eye(n, dtype=int)) % p
    Mk, k = Pr, 0
    while Mk.any():
        if k == N * n:
            raise RuntimeError("the synchronization error does not vanish")
        Mk = (M_cl @ Mk) % p
        k += 1
    return k


# ---------------------------------------------------------------------------------------------------------- #
# ONE RUN
# ---------------------------------------------------------------------------------------------------------- #
def run(s: System) -> Results:
    """Check, simulate and analyse one system, printing a report; return the results."""
    p, A, B, K = s.p, s.A, s.B, s.K
    leader = s.G is not None  # pinning control with a leader
    N, n, m = s.E.shape[0], A.shape[0], B.shape[1]
    A_cl = (A - B @ K) % p  # closed-loop matrix of a single agent
    target, error = ("x_0", "delta") if leader else ("alpha", "eps")  # names in the report

    # 1) assumptions guaranteeing synchronization; with a leader, on the augmented graph
    agents = f"N = {N} followers and a leader" if leader else f"N = {N} agents"
    section(f"{s.name} | System over F_{p}: {agents}, n = {n} states, m = {m} input(s)")
    if s.description:
        print(s.description)
    if leader:
        check_pinning(s.E, s.G, p)
        E = pinning_graph(s.E, s.G, p)
        print("E (followers) =", s.E, sep="\n")
        print(f"P_E(λ)      = {poly_str(charpoly_mod(s.E, p))}   "
              f"(nilpotent, index {nilpotency_index(s.E, p)})")
        print("pinning gains g =", np.diag(s.G))
        print("augmented graph matrix (leader last) =", E, sep="\n")
    else:
        E = s.E
    check_assumptions(A, B, K, E, p)
    L = laplacian(E, p)
    char_A = charpoly_mod(A, p)
    mu = nilpotency_index(A_cl, p)
    print("L =", L, sep="\n")
    print(f"{'P_E_aug(λ)' if leader else 'P_E(λ)':<12}= {poly_str(charpoly_mod(E, p))}   "
          f"(eigenvalues 1, 0, ..., 0)")
    print(f"P_A-BK(λ)   = {poly_str(charpoly_mod(A_cl, p))}   (nilpotent, index {mu})")
    print(f"P_L(λ)      = {poly_str(charpoly_mod(L, p))}")
    print(f"P_A(λ)      = {poly_str(char_A)}   (A invertible: {char_A[-1] != 0})")

    # 2) weights of the common trajectory alpha = sum_i w_i x_i
    section(f"{s.name} | Consensus weights")
    w, nu = consensus_weights(E, p)
    print(f"w = {w}   (rows of {'E_aug' if leader else 'E'}^k coincide from k = {nu})")
    if leader:
        print("the common trajectory is the leader: alpha = x_0")

    # 3) initial state with a nontrivial common trajectory
    section(f"{s.name} | Initial state")
    rng = np.random.default_rng(s.seed)
    X0 = random_initial_state(w, n, p, rng)
    print("X0 (row i = x_i(0)" + (", last row x_0(0)) =" if leader else ") ="), X0, sep="\n")
    print(f"{target}(0) =", (w @ X0) % p)

    # 4) simulation, cross-checked against the stacked closed-loop model
    section(f"{s.name} | Trajectories")
    X = simulate(A, B, K, L, X0, s.k_max, p)
    M_cl = closed_loop_matrix(A, B, K, L, p)
    check_against_stacked_model(M_cl, X, p)
    print_trajectories(X, p, leader)
    print("(agent-wise simulation matches the stacked closed-loop model)")

    # 5) analysis of the synchronization
    section(f"{s.name} | Synchronization")
    alpha, eps = sync_error(X, w, p)
    err = np.count_nonzero(eps, axis=(1, 2))  # Hamming weight: number of nonzero entries
    k_sync = sync_step(err)
    follows_A = all(np.array_equal(alpha[k + 1], (A @ alpha[k]) % p) for k in range(s.k_max))
    nontrivial = bool(alpha.any(axis=1).all())
    k_worst = worst_case_sync_steps(M_cl, w, n, p)

    print(f"Hamming weight of {error}(k):", err)
    print("synchronized from k =", k_sync if k_sync is not None else f"> {s.k_max} (not reached)")
    print(f"{target}(k+1) = A {target}(k) for all k:", follows_A)
    print(f"{target}(k) != 0 for all k (nontrivial):", nontrivial)
    print(f"period of {target}:", orbit_period(A, alpha[0], p))
    print(f"worst case over all initial states: {k_worst} steps "
          f"(bound nu * mu = {nu} * {mu} = {nu * mu})")

    G = s.G if leader else np.zeros_like(s.E)
    return Results(name=s.name, p=p, A=A, B=B, K=K, E=s.E, G=G, leader=leader, seed=s.seed,
                   w=w, X=X, alpha=alpha, eps=eps, err=err, k_sync=k_sync)


def main(protocol: str, name: str, plot: bool, use_latex: bool, line_width: float,
         line_style: str) -> None:
    """Simulate the system with the given name, save the results and, if asked, plot them."""
    if protocol not in SYSTEMS_FILES:
        raise ValueError(f"protocol '{protocol}' unknown; available: {list(SYSTEMS_FILES)}")
    if plot:
        check_line_style(line_style)  # fail before the simulation, not after it
    results = run(load_system(SYSTEMS_FILES[protocol], name, pinning=protocol == "pinning"))

    section(f"{name} | Output")
    data_file = save_results(results, DATA_DIR)
    print(f"data:    {data_file}")
    if plot:
        set_plot_style(use_latex)
        for fig_file in plot_results(load_results(data_file), FIG_DIR, line_width, line_style):
            print(f"figure:  {fig_file}")
        plt.show()


if __name__ == "__main__":
    # "leaderless": systems_leaderless.yaml; "pinning": with a leader, systems_pinning.yaml
    PROTOCOL = "pinning"
    # leaderless: "lls4", "lls5_1", "lls5_2", "lls4_E5_1", "lls4_E5_2", "lls4_E5_3"; pinning: "pin4"
    SYSTEM = "pin4"
    # True: plot the saved data to fig/; False: only simulate and save the data to data/
    PLOT = False
    # True: plot text typeset by LaTeX (needs TeX with cm-super); False: matplotlib's Computer Modern
    USE_LATEX = True
    # width of the lines joining the agents' values in the trajectory plot (in points)
    LINE_WIDTH = 1.0
    # "stairs": each value held until the next step; "linear": straight lines between the steps
    LINE_STYLE = "stairs"
    main(PROTOCOL, SYSTEM, PLOT, USE_LATEX, LINE_WIDTH, LINE_STYLE)
