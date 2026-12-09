# Leaderless Synchronization and Pinning Control over Finite Fields

This folder contains a Python simulation of **leaderless synchronization** and **pinning control with a leader** for networks of identical linear agents whose states, inputs and gains take values in a finite field 𝔽<sub><i>p</i></sub>, together with LaTeX notes that describe the model, the conditions and the simulated examples.

The code accompanies the IEEE CDC 2026 paper *Consensus and Synchronization of Multi-agent Systems over Finite Fields – Graph Topologies* and is part of its extended version, submitted to *Automatica* (see [Citation](#citation)).

**Authors:**\
Kristian Hengster-Movrić, *Czech Technical University in Prague, Czech Republic*\
Šimon Lehký, *Czech Technical University in Prague, Czech Republic*\
Farnaz Adib Yaghmaie, *Linköping University, Sweden*

<p align="center">
  <img src="fig/preview/lls4_trajectories.png" width="45%" alt="Leaderless synchronization of the system lls4">
  &nbsp;&nbsp;
  <img src="fig/preview/pin4_trajectories.png" width="45%" alt="Pinning control of the system pin4">
</p>
<p align="center"><em>The same four agents under leaderless synchronization (<code>lls4</code>, left) and under pinning control with a leader (<code>pin4</code>, right). Both reach exact agreement at step 12.</em></p>

## Contents

- [Overview](#overview)
- [Model](#model)
- [Folder structure](#folder-structure)
- [Requirements](#requirements)
- [Usage](#usage)
- [Defining a system](#defining-a-system)
- [Output](#output)
- [Included systems](#included-systems)
- [Notes](#notes)
- [Citation](#citation)
- [License](#license)

## Overview

Over a finite field there is no gradual convergence: two agents either hold exactly the same state or they do not. Under the conditions below, the agents reach exact agreement after a finite number of steps and from then on move together. The synchronization error is measured by its Hamming weight $\lVert \varepsilon(k) \rVert_0$, the number of nonzero entries.

For a chosen system, one run of `sync_over_finite_fields.py`

1. checks the synchronization conditions and stops with a clear message if one fails,
2. computes the consensus weights $w$, which define the common trajectory,
3. draws a random initial state from a fixed seed, so every run is reproducible,
4. simulates the distributed protocol agent by agent and cross-checks it at every step against the stacked closed-loop model,
5. reports the step from which the agents are synchronized and the worst case over **all** initial states, and compares it with the theoretical bound $\nu\mu$,
6. saves the results to `data/` and, if asked, plots them to `fig/`.

All arithmetic is integer arithmetic modulo the prime $p$.

## Model

Each agent $i$ has the dynamics

```math
x_i(k+1) = A\,x_i(k) + B\,u_i(k),
```

with the state $x_i(k)$ of $n$ entries and the input $u_i(k)$ of $m$ entries, all in 𝔽<sub><i>p</i></sub>, as are the entries of $A$, $B$ and $K$.

### Leaderless synchronization

The $N$ agents communicate over a graph described by the $N \times N$ matrix $E$ with entries in 𝔽<sub><i>p</i></sub>, where $`e_{ij} \neq 0`$ means that agent $i$ receives the state of agent $j$. Each agent runs

```math
u_i(k) = -K \Big( x_i(k) - \sum_{j=1}^{N} e_{ij}\, x_j(k) \Big),
```

that is, $u_i(k) = -K \sum_j \ell_{ij} x_j(k)$ with the Laplacian $L = I - E$. The agents synchronize in finitely many steps if

- $E$ is row-stochastic over 𝔽<sub><i>p</i></sub> with the characteristic polynomial $(\lambda - 1)\lambda^{N-1}$, i.e. the eigenvalues $1, 0, \ldots, 0$,
- $A - BK$ is nilpotent, with the nilpotency index $\mu$.

The powers of $E$ then reach $E^k = \mathbf{1} w^\top$ for all $k \geq \nu$, and all agents follow the common trajectory

```math
\alpha(k) = \sum_{i=1}^{N} w_i\, x_i(k), \qquad \alpha(k+1) = A\,\alpha(k),
```

after at most $\nu\mu$ steps, for every initial state.

### Pinning control

$N$ followers communicate over a nilpotent graph $E$ (nilpotency index $\nu$), and the leader, agent $0$, is not controlled: $x_0(k+1) = A x_0(k)$. Follower $i$ receives the leader's state with the pinning gain $g_i$, collected in $G = \mathrm{diag}(g_1, \ldots, g_N)$, where $E + G$ is row-stochastic. Each follower runs

```math
u_i(k) = -K \Big( x_i(k) - \sum_{j=1}^{N} e_{ij}\, x_j(k) - g_i\, x_0(k) \Big).
```

The script adds the leader to the graph as node $N+1$:

```math
\bar{E} = \begin{bmatrix} E & G\mathbf{1} \\ \mathbf{0}^\top & 1 \end{bmatrix}.
```

$\bar{E}$ satisfies the leaderless conditions with $w = e_{N+1}$, so $\alpha(k) = x_0(k)$ and all followers reach the leader after at most $\nu\mu$ steps. Both protocols are therefore simulated by the same code. The leader is called agent $0$ in the report and in the figures.

The derivations and all details are in the [notes](notes/root.pdf).

## Folder structure

```
generate_graph_topologies/           # admissible graph topologies and their figures
generate_T_modulo_p/                 # invertible row-stochastic matrices T over F_p
sync_over_finite_fields/             # this folder
├── sync_over_finite_fields.py       # the method: network model, simulation, analysis; settings at the bottom
├── utils.py                         # general tools: YAML loading, linear algebra over F_p, data, report, plots
├── systems_leaderless.yaml          # leaderless systems: p, A, B, K, E
├── systems_pinning.yaml             # pinning systems: p, A, B, K, E, G
├── data/                            # results, one <name>.npz file per system
├── fig/                             # figures, <name>_trajectories.pdf and <name>_heatmaps.pdf
│   └── preview/                     # PNG copies of two figures, for this README
├── notes/                           # LaTeX notes: root.tex, root.pdf, doc_parts/, figures/
├── .gitignore
└── README.md
```

All paths below are relative to this folder.

## Requirements

- Python 3.9 or newer
- [NumPy](https://numpy.org), [Matplotlib](https://matplotlib.org) 3.7 or newer and [PyYAML](https://pyyaml.org):

  ```bash
  pip install numpy matplotlib pyyaml
  ```

- *Optional:* a LaTeX installation with the `cm-super` package (included in the full TeX Live and MacTeX) to typeset the text in the figures with LaTeX (`USE_LATEX = True`). Without it, set `USE_LATEX = False`. Matplotlib then uses its own copy of Computer Modern, and the figures look almost the same.

## Usage

The settings are at the bottom of `sync_over_finite_fields.py`:

```python
PROTOCOL = "pinning"   # "leaderless" or "pinning"
SYSTEM = "pin4"        # name of a system in the matching YAML file
PLOT = False           # True: also plot the results to fig/
USE_LATEX = True       # True: text in the figures typeset by LaTeX
LINE_WIDTH = 1.0       # line width in the trajectory plot, in points
LINE_STYLE = "stairs"  # "stairs" or "linear"
```

| Setting | Values | Meaning |
| --- | --- | --- |
| `PROTOCOL` | `"leaderless"`, `"pinning"` | protocol to simulate; the system is read from `systems_leaderless.yaml` or `systems_pinning.yaml` |
| `SYSTEM` | a system name | `lls4`, `lls5_1`, `lls5_2`, `lls4_E5_1`, `lls4_E5_2`, `lls4_E5_3` (leaderless) or `pin4` (pinning) |
| `PLOT` | `True`, `False` | plot the saved data to `fig/` and show the figures; otherwise only simulate and save the data |
| `USE_LATEX` | `True`, `False` | text in the figures typeset by LaTeX (needs `cm-super`) or by Matplotlib in Computer Modern |
| `LINE_WIDTH` | number | width of the lines joining the agents' values in the trajectory plot, in points |
| `LINE_STYLE` | `"stairs"`, `"linear"` | each value held until the next step, or straight lines between the steps |

Then run

```bash
cd sync_over_finite_fields
python sync_over_finite_fields.py
```

The script finds its YAML files and writes to `data/` and `fig/` relative to its own location, so it can also be started from the repository root as `python sync_over_finite_fields/sync_over_finite_fields.py`.

The run prints a report in five parts: the system and its conditions (characteristic polynomials of $E$, $A - BK$, $L$ and $A$), the consensus weights, the initial state, the table of trajectories (a state such as $[1\ 1\ 2\ 2]^\top$ is written as `1122`) and the synchronization summary. For `lls4`, the summary reads

```
=== lls4 | Synchronization ===
Hamming weight of eps(k): [14 14 14 14 12 10 10  8  8  6  4  2  0  0  0  0  0  0  0  0  0]
synchronized from k = 12
alpha(k+1) = A alpha(k) for all k: True
alpha(k) != 0 for all k (nontrivial): True
period of alpha: 4
worst case over all initial states: 12 steps (bound nu * mu = 3 * 4 = 12)
```

## Defining a system

Each system is one entry under `systems:` in a YAML file. A leaderless example (`lls4`):

```yaml
systems:
  lls4:
    description: 4 agents with 4 states
    p: 3
    A:
      - [0, 1, 0, 0]
      - [0, 0, 1, 0]
      - [0, 0, 0, 1]
      - [1, 2, 0, 2]
    B: [[0], [0], [0], [1]]
    K: [[1, 2, 0, 2]]
    E:
      - [1, 2, 0, 1]
      - [2, 2, 1, 2]
      - [2, 2, 1, 2]
      - [0, 1, 0, 0]
    k_max: 20
    seed: 1
```

| Field | Meaning |
| --- | --- |
| `description` | short text printed in the report (optional) |
| `p` | field characteristic, a prime; all entries are reduced modulo $p$ |
| `A` | $n \times n$ agent dynamics, one list per row |
| `B` | $n \times m$ input matrix, one list per row; a single input is a column, e.g. `[[0], [1]]` |
| `K` | $m \times n$ feedback gain; $A - BK$ must be nilpotent |
| `E` | $N \times N$ graph matrix; leaderless: row-stochastic with the eigenvalues $1, 0, \ldots, 0$; pinning: the nilpotent follower graph |
| `G` | pinning only: $N \times N$ diagonal matrix of pinning gains, $E + G$ row-stochastic |
| `k_max` | number of simulated steps |
| `seed` | seed of the random initial state (optional, default `1`) |

A pinning system has the same fields plus `G` and goes to `systems_pinning.yaml`. System names must differ across the two files, because the name is also the name of the saved files. If a condition is not met, the script stops with a message that names it, e.g. `E is not row-stochastic over F_p`.

## Output

**Data.** Every run saves `data/<name>.npz`. It holds the system (`p`, `A`, `B`, `K`, `E`, `G`, `leader`, `seed`) and the results:

| Key | Shape | Content |
| --- | --- | --- |
| `w` | $(N)$ | consensus weights, $\alpha(k) = \sum_i w_i x_i(k)$ |
| `X` | $(k_{\max}+1,\ N,\ n)$ | states, `X[k, i]` is the state of agent `i + 1` at step `k`; with a leader, the last agent is the leader |
| `alpha` | $(k_{\max}+1,\ n)$ | common trajectory $\alpha(k)$; with a leader, $x_0(k)$ |
| `eps` | $(k_{\max}+1,\ N,\ n)$ | synchronization errors $x_i(k) - \alpha(k)$ |
| `err` | $(k_{\max}+1)$ | Hamming weight $\lVert \varepsilon(k) \rVert_0$ |
| `k_sync` | scalar | first step from which the error stays zero; `-1` if it is not reached within the run |

With a leader, $N$ in the shapes above counts the leader too. Load the data with plain NumPy or as a `Results` object:

```python
import numpy as np
from utils import load_results

X = np.load("data/lls4.npz")["X"]
results = load_results("data/lls4.npz")
```

**Figures.** With `PLOT = True`, every run saves two PDF figures to `fig/`, sized for one column of the Automatica template (3.31 in wide):

- `<name>_trajectories.pdf`: one panel per state component with the values of all agents over the steps; the grey band is $\alpha(k)$, or the leader $x_0(k)$ with pinning. The bottom panel shows the number of mismatched entries of each agent, $\lVert x_i(k) - \alpha(k) \rVert_0$.
- `<name>_heatmaps.pdf`: one panel per state component with the values of all agents and of $\alpha(k)$ as coloured cells. The bottom panel shows the total error $\lVert \varepsilon(k) \rVert_0$.

In both figures, a dashed line marks the step from which the agents are synchronized.

## Included systems

All systems are over 𝔽<sub>3</sub> and are simulated from a random initial state with the seed `1` (`2` for `lls5_2`). The column *this run* refers to that initial state, *worst case* to all initial states.

| System | Description | $N$ | $n$ | $\nu$ | $\mu$ | Synchronized from $k$, this run | Worst case | Bound $\nu\mu$ |
| --- | --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `lls4` | 4 agents with 4 states | 4 | 4 | 3 | 4 | 12 | 12 | 12 |
| `lls5_1` | 5 agents with 5 states, $A^8 = I$ | 5 | 5 | 4 | 5 | 20 | 20 | 20 |
| `lls5_2` | 5 agents with 5 states, $A^6 = I$ | 5 | 5 | 3 | 5 | 15 | 15 | 15 |
| `lls4_E5_1` | agents of `lls4` on the graph of `lls5_1` | 5 | 4 | 4 | 4 | 15 | 16 | 16 |
| `lls4_E5_2` | agents of `lls4` on the graph of `lls5_2` | 5 | 4 | 3 | 4 | 12 | 12 | 12 |
| `lls4_E5_3` | agents of `lls4` on a sparse graph with 7 edges | 5 | 4 | 4 | 4 | 16 | 16 | 16 |
| `pin4` | agents of `lls4`, 4 followers, the leader pins follower 4 | 4 + leader | 4 | 3 | 4 | 12 | 12 | 12 |

`lls4` and `pin4` use the same agents and the same initial states of agents 1 to 4, so they compare the two protocols directly (see the figure at the top).

## Notes

[`notes/root.pdf`](notes/root.pdf) (7 pages) summarizes the method and the results:

- **Chapter 1, Leaderless Synchronization:** model, synchronization conditions, simulation, agent models, communication graphs, simulated systems, initial states and results.
- **Chapter 2, Pinning Control:** model and conditions, the augmented graph, simulation and the example `pin4`.

To rebuild the PDF, run `pdflatex root.tex` twice in `notes/`. The figures in `notes/figures/` are copies of the corresponding PDFs in `fig/`.

## Citation

If you use this code, please cite the paper

K. Hengster-Movrić, Š. Lehký and F. Adib Yaghmaie, "Consensus and Synchronization of Multi-agent Systems over Finite Fields – Graph Topologies," *65th IEEE Conference on Decision and Control (CDC)*, Honolulu, Hawaii, USA, December 2026.

```bibtex
@inproceedings{hengster2026cdc,
  author    = {Hengster-Movri{\'c}, Kristian and Lehk{\'y}, {\v{S}}imon and Adib Yaghmaie, Farnaz},
  title     = {Consensus and Synchronization of Multi-agent Systems over Finite Fields -- Graph Topologies},
  booktitle = {65th IEEE Conference on Decision and Control (CDC)},
  address   = {Honolulu, Hawaii, USA},
  year      = {2026}
}
```

The extended version of the paper is submitted to *Automatica*:

K. Hengster-Movrić, Š. Lehký and F. Adib Yaghmaie, "Consensus and Synchronization of Multi-agent Systems over Finite Fields," submitted to *Automatica*, 2026.

```bibtex
@unpublished{hengster2026automatica,
  author = {Hengster-Movri{\'c}, Kristian and Lehk{\'y}, {\v{S}}imon and Adib Yaghmaie, Farnaz},
  title  = {Consensus and Synchronization of Multi-agent Systems over Finite Fields},
  note   = {Submitted to Automatica},
  year   = {2026}
}
```

## License

The code is released under the [BSD 3-Clause License](../LICENSE).

© 2026 Šimon Lehký / Czech Technical University in Prague
