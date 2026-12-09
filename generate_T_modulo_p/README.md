# Generating Invertible Row-Stochastic Matrices over Finite Fields

This folder contains Python implementations of methods that generate **uniformly random invertible row-stochastic matrices** $T$ over a finite field 𝔽<sub><i>p</i></sub>, together with plots of the densities and cardinalities of the matrix sets involved.

The code accompanies the IEEE CDC 2026 paper *Consensus and Synchronization of Multi-agent Systems over Finite Fields – Graph Topologies* (see [Citation](#citation)).

**Authors:**\
Kristian Hengster-Movrić, *Czech Technical University in Prague, Czech Republic*\
Šimon Lehký, *Czech Technical University in Prague, Czech Republic*\
Farnaz Adib Yaghmaie, *Linköping University, Sweden*

<p align="center">
  <img src="fig/preview/delta_RS_Np.png" width="55%" alt="Probability that one sampling-and-rejection trial succeeds, over N and p">
</p>
<p align="center"><em>Probability δ<sub>N,p</sub><sup>RS</sup> that a uniformly random row-stochastic matrix is invertible and not a permutation matrix, over the matrix dimension N and the field characteristic p.</em></p>

## Contents

- [Overview](#overview)
- [Matrix sets](#matrix-sets)
- [Methods](#methods)
- [Folder structure](#folder-structure)
- [Requirements](#requirements)
- [Usage](#usage)
- [Results](#results)
- [Citation](#citation)
- [License](#license)

## Overview

An $N \times N$ matrix $T$ over 𝔽<sub><i>p</i></sub> is **row-stochastic** if every row sums to $1$ modulo $p$, i.e. $T\mathbf{1} = \mathbf{1}$. In the paper, the graphs on which the agents synchronize are described by admissible graph matrices $E$: row-stochastic, with the eigenvalues $1, 0, \ldots, 0$. If $T$ is invertible and row-stochastic, the similarity transformation

```math
E' = T^{-1} E\, T
```

keeps both properties, so $E'$ is admissible too. Starting from a few seed matrices, such transformations generate all admissible graph matrices. A permutation matrix $T$ only relabels the nodes, so the permutation matrices are excluded.

This folder provides four methods that generate such matrices $T$ uniformly at random. It also provides plots of how likely a random row-stochastic matrix is to be usable and how many triangular matrices exist. All arithmetic is integer arithmetic modulo the prime $p$. The graphs that such matrices generate are drawn in the folder [`generate_graph_topologies`](../generate_graph_topologies).

## Matrix sets

| Set | Matrices | Size |
| --- | --- | --- |
| $M^{RS}_{N,p}$ | row-stochastic | $p^{N(N-1)}$ |
| $G^{RS}_{N,p}$ | invertible row-stochastic, a group | $p^{N-1} \prod_{i=0}^{N-2} (p^{N-1} - p^i)$ |
| $\mathcal{P}_N$ | permutation matrices, a subgroup of $G^{RS}_{N,p}$ | $N!$ |
| $U^{RS}_{N,p}$ | upper triangular in $G^{RS}_{N,p}$, without $I_N$ | $(p-1)^{N-1} p^{(N-1)(N-2)/2} - 1$ |

$I_N$ is the only triangular permutation matrix, so $U^{RS}_{N,p}$ contains no permutation matrices. The probability that a uniformly random row-stochastic matrix is invertible and not a permutation matrix is

```math
\delta^{RS}_{N,p} = \frac{|G^{RS}_{N,p}| - N!}{|M^{RS}_{N,p}|} = \prod_{i=1}^{N-1} \Big( 1 - \frac{1}{p^{i}} \Big) - \frac{N!}{p^{N(N-1)}} .
```

For $N \geq 2$, it is zero only for $N = 2$, $p = 2$; it grows with $p$ towards $1$ and, for a fixed $p$, stays bounded away from zero as $N$ grows.

## Methods

| Method | Generates, uniformly | How | Cost |
| --- | --- | --- | --- |
| **SAR**, sampling and rejection | $G^{RS}_{N,p} \setminus \mathcal{P}_N$ | $T$ drawn uniformly from $M^{RS}_{N,p}$ until it is invertible and not a permutation matrix | $\mathcal{O}(N^3)$ per trial, on average $1/\delta^{RS}_{N,p}$ trials |
| **IB**, invertible block | $G^{RS}_{N,p} \setminus \mathcal{P}_N$ | $T = Q S Q^{-1}$, see below; invertible and row-stochastic by construction | no determinant; redrawn only if $T$ is a permutation matrix |
| **UT**, upper triangular form | $U^{RS}_{N,p}$ | nonzero diagonal, free entries above it, the last column fixed by $T\mathbf{1} = \mathbf{1}$ | $\mathcal{O}(N^2)$, no invertibility check |
| **LT**, lower triangular form | lower triangular counterpart of $U^{RS}_{N,p}$ | the UT matrix with its rows and columns reversed, so the first column is fixed by $T\mathbf{1} = \mathbf{1}$ | as UT |

The invertible block method builds

```math
S = \begin{bmatrix} S_{N-1} & \mathbf{0} \\ c^\top & 1 \end{bmatrix}, \qquad Q = \begin{bmatrix} I_{N-1} & \mathbf{1} \\ \mathbf{0}^\top & 1 \end{bmatrix}, \qquad T = Q S Q^{-1},
```

with $`S_{N-1}`$ uniform among the invertible $(N-1) \times (N-1)$ matrices, built row by row from rows linearly independent of the previous ones, and $c$ a uniformly random vector of $N-1$ entries in 𝔽<sub><i>p</i></sub>. As $S$ fixes $`\mathbf{e}_N`$ and $`Q\mathbf{e}_N = \mathbf{1}`$, $T$ is row-stochastic, and the map $S \mapsto Q S Q^{-1}$ is a bijection onto $`G^{RS}_{N,p}`$, which gives its size in the table above.

SAR and UT follow the algorithms of the same names in the paper, and IB its construction of $`G^{RS}_{N,p}`$ through $Q$. With `EXCLUDE_PERMUTATIONS = False`, the methods also return permutation matrices: SAR and IB then sample all of $`G^{RS}_{N,p}`$, and UT and LT include $`I_N`$.

## Folder structure

```
generate_graph_topologies/          # admissible graph topologies generated with such matrices T
generate_T_modulo_p/                # this folder
├── generate_T_modulo_p.py          # the methods SAR, IB, UT, LT and their checks; settings at the bottom
├── plot_density.py                 # densities and cardinalities over N and p; settings at the bottom
├── utils.py                        # general tools: linear algebra over F_p, set sizes, report, plot style
├── fig/                            # figures, <quantity>_Np.pdf, <quantity>_N.pdf and <quantity>_p.pdf
│   └── preview/                    # PNG copy of one figure, for this README
├── requirements.txt
├── .gitignore
└── README.md
sync_over_finite_fields/            # synchronization and pinning control over F_p
```

All paths below are relative to this folder.

## Requirements

- Python 3.9 or newer
- [NumPy](https://numpy.org) and [Matplotlib](https://matplotlib.org):

  ```bash
  pip install -r requirements.txt
  ```

- *Optional:* a LaTeX installation with the `cm-super` package (included in the full TeX Live and MacTeX) to typeset the text in the figures with LaTeX (`USE_LATEX = True` in `plot_density.py`). Without it, Matplotlib uses its own copy of Computer Modern, and the figures look almost the same.

## Usage

Both scripts have their settings at the bottom and are run from this folder:

```bash
cd generate_T_modulo_p
python generate_T_modulo_p.py
python plot_density.py
```

### Generating matrices

```python
METHOD = "SAR"               # "SAR", "IB", "UT" or "LT"
N = 3                        # matrix dimension
P = 3                        # field characteristic, a prime
NUM_SAMPLES = 10_000         # number of generated matrices
SEED = 1                     # seed of the random generator
EXCLUDE_PERMUTATIONS = True  # as in the paper
```

| Setting | Values | Meaning |
| --- | --- | --- |
| `METHOD` | `"SAR"`, `"IB"`, `"UT"`, `"LT"` | generation method, see [Methods](#methods) |
| `N`, `P` | integer, prime | matrix dimension $N$ and field characteristic $p$ |
| `NUM_SAMPLES` | integer | number of generated matrices; several times the size of the target set to find all of its matrices |
| `SEED` | integer | seed of the random generator, so that every run is reproducible |
| `EXCLUDE_PERMUTATIONS` | `True`, `False` | exclude the permutation matrices (UT, LT: $I_N$), as in the paper |

The run prints the sizes of the matrix sets, the first generated matrix and a summary of all of them: how many are row-stochastic, invertible and permutation matrices, the average number of trials compared with the expected one, and how many distinct matrices were found, compared with the size of the target set. For the settings above:

```
=== SAR | 10000 matrices ===
row-stochastic:          10000 of 10000
invertible:              10000 of 10000
permutation matrices:    0
trials per matrix:       1.73 on average (expected 1.71)
distinct matrices:       426 of 426 in the target set
occurrences per matrix:  min 7, mean 23.5, max 39
```

If the target set is empty, for example $G^{RS}_{2,2} \setminus \mathcal{P}_2$, the script stops with a message instead of sampling forever.

To use a method in your own code, import it. Each method returns the matrix and the number of trials it took:

```python
import numpy as np
from generate_T_modulo_p import sampling_and_rejection

rng = np.random.default_rng(1)
T, trials = sampling_and_rejection(N=4, p=5, rng=rng)
```

### Density and cardinality plots

```python
QUANTITIES_TO_PLOT = ["delta_RS", "card_U"]  # also available: "delta_URS"
N_VALUES = list(range(2, 10))                # N for the densities
P_VALUES = [2, 3, 5, 7, 11, 13, 17, 19]      # p for the densities
N_VALUES_CARD = [2, 3]                       # N for the cardinality
P_VALUES_CARD = [2, 3, 5, 7]                 # p for the cardinality
SHOW = True                                  # True: also show the figures in windows
USE_LATEX = False                            # True: text typeset by LaTeX
```

| Quantity | Formula | Meaning |
| --- | --- | --- |
| `delta_RS` | $`\delta^{RS}_{N,p} = (\lvert G^{RS}_{N,p} \rvert - N!) / p^{N(N-1)}`$ | probability that one SAR trial succeeds |
| `delta_URS` | $`\delta^{URS}_{N,p} = \lvert U^{RS}_{N,p} \rvert / (\lvert G^{RS}_{N,p} \rvert - N!)`$ | share of the upper triangular matrices among all invertible row-stochastic non-permutation matrices |
| `card_U` | $\lvert U^{RS}_{N,p} \rvert = (p-1)^{N-1} p^{(N-1)(N-2)/2} - 1$ | number of matrices UT can generate |

The cardinality grows like $p^{N^2/2}$, so it has its own, smaller grid. For every quantity, the script prints a table of its values and saves three figures to `fig/`: a surface over $(N, p)$ (`<quantity>_Np.pdf`), curves over $N$, one for each $p$ (`<quantity>_N.pdf`), and curves over $p$, one for each $N$ (`<quantity>_p.pdf`). The fonts are sized for figures that are scaled down to about half the page width in the paper.

## Results

The sizes of the target sets of the methods for small $N$ and $p$, as in the cardinality table of the paper:

| $N$ | $p$ | SAR, IB: $\lvert G^{RS}_{N,p} \setminus \mathcal{P}_N \rvert$ | UT, LT: $\lvert U^{RS}_{N,p} \rvert$ | $\delta^{RS}_{N,p}$ |
| :-: | :-: | :-: | :-: | :-: |
| 2 | 3 | 4 | 1 | 0.4444 |
| 3 | 2 | 18 | 1 | 0.2812 |
| 3 | 3 | 426 | 11 | 0.5844 |
| 4 | 2 | 1320 | 7 | 0.3223 |
| 4 | 3 | 303240 | 215 | 0.5706 |

With the default settings (`NUM_SAMPLES = 10_000`, `SEED = 1`), all four methods find every matrix of their target set for $N = 3$, $p = 3$: 426 with SAR and IB, 11 with UT and LT.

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

## License

The code is released under the [BSD 3-Clause License](../LICENSE).

© 2026 Farnaz Adib Yaghmaie / Linköping University  
© 2026 Šimon Lehký / Czech Technical University in Prague
