# Generation of Invertible Row-Stochastic Matrices over Finite Fields
This repository provides Python implementations for generating **invertible row-stochastic matrices over a finite field**, where the field is defined by a prime modulus `p`.

Three generation approaches are included:
-   **Rejection sampling** — generates row-stochastic matrices and
    rejects singular ones.
-   **Invertible-block construction** — constructs an invertible
    row-stochastic matrix directly from an invertible submatrix.
-   **Triangular construction** — generates invertible row-stochastic
    matrices with an upper- or lower-triangular structure.

The repository also contains scripts for analyzing and visualizing the
**density and cardinality** of the considered matrix sets.

## Files
```text
sampling_rejection.py     Rejection-sampling method
invertible_block.py       Invertible-block construction
triangular_form.py        Triangular construction
density_plot.py           Density analysis and plots
density_plot_refine.py    Refined density/cardinality plots
cardinality_plot.py       Cardinality analysis and plots
fig/                      Generated figures
```

## Installation
Install the required Python packages with:
```bash
pip install -r requirements.txt
```
The main dependencies are `numpy` and `matplotlib`.

## Usage
Each generation method, as well as the plotting scripts, can be run directly, for example:
```bash
python sampling_rejection.py
python density_plot.py
```
The matrix dimension `N` and prime modulus `p` can be changed in the
corresponding scripts.

## Notes
-   `p` is assumed to be prime.
-   All relevant operations are performed modulo `p`.
-   The generated matrices are invertible, and their rows sum to `1`
    modulo `p`.
-   The triangular method generates only the triangular subset of the
    considered matrices.

## Authors
Kristian Hengster-Movrić, *Czech Technical University in Prague, Czech Republic*\
Šimon Lehký, *Czech Technical University in Prague, Czech Republic*\
Farnaz Adib Yaghmaie, *Linköping University, Sweden*
