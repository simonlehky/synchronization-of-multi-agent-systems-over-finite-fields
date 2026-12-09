# Synchronization of Multi-agent Systems over Finite Fields

This repository contains Python code for multi-agent systems whose agents store and exchange only values from a finite field 𝔽<sub><i>p</i></sub>. It simulates leaderless synchronization and pinning control, in which the agents reach exact agreement after finitely many steps, and generates the invertible row-stochastic matrices that produce new communication graphs for them, together with the graphs themselves.

The code accompanies the IEEE CDC 2026 paper *Consensus and Synchronization of Multi-agent Systems over Finite Fields – Graph Topologies* (see [Citation](#citation)).

**Authors:**\
Kristian Hengster-Movrić, *Czech Technical University in Prague, Czech Republic*\
Šimon Lehký, *Czech Technical University in Prague, Czech Republic*\
Farnaz Adib Yaghmaie, *Linköping University, Sweden*

<p align="center">
  <img src="sync_over_finite_fields/fig/preview/lls4_trajectories.png" width="40%" alt="Leaderless synchronization of four agents over F_3">
  &nbsp;&nbsp;
  <img src="sync_over_finite_fields/fig/preview/pin4_trajectories.png" width="40%" alt="Pinning control of the same four agents with a leader">
</p>
<p align="center"><em>Four agents over 𝔽<sub>3</sub> reaching exact agreement in finitely many steps, without a leader (left) and following a leader (right).</em></p>

## About

Agents that store and exchange only values from a finite alphabet arise, for example, in IoT devices, in sensor networks with little memory and in discretized orientations of rigid bodies. The paper studies consensus and synchronization of identical linear agents whose states, inputs and gains take values in a finite field 𝔽<sub><i>p</i></sub>, with all arithmetic modulo a prime $p$. Under the right conditions on the agents and on the communication graph, the agents reach **exact agreement after a finite number of steps**, either on a common trajectory (leaderless synchronization) or on the trajectory of a leader (pinning control).

The graphs that guarantee synchronization are described by admissible graph matrices: row-stochastic over 𝔽<sub><i>p</i></sub>, with the eigenvalues $1, 0, \ldots, 0$. New admissible graph matrices are generated from a seed matrix $E$ by the similarity transformation $T^{-1} E T$ with an invertible row-stochastic matrix $T$. This repository contains the code for all of it: the synchronization itself, the generation of the matrices $T$ and the graphs that these matrices generate.

## Contents

| Folder | What it does |
| --- | --- |
| [`sync_over_finite_fields`](sync_over_finite_fields) | Simulates leaderless synchronization and pinning control: checks the synchronization conditions, simulates the network, finds the step from which the agents agree and the worst case over all initial states, and plots the results. Includes LaTeX notes with the model and the examples. |
| [`generating_T_modulo_p`](generating_T_modulo_p) | Generates uniformly random invertible row-stochastic matrices $T$ over 𝔽<sub><i>p</i></sub>, which transform admissible graph matrices into further admissible ones, by sampling and rejection, an invertible block construction and triangular forms. Plots how the densities and cardinalities of these matrix sets depend on $N$ and $p$. |
| [`generating_graph_topologies`](generating_graph_topologies) | Generates admissible graph topologies $T^{-1} E_0 T$ from a seed graph matrix $E_0$ with matrices $T$ from sampling and rejection, the upper triangular form and the upper block-triangular form, keeps only graphs that differ by more than a relabeling of the agents, checks them and draws them as the figures of the paper. |

Each folder has its own README with the method, the settings and the results.

```
synchronization-of-multi-agent-systems-over-finite-fields/
├── sync_over_finite_fields/        # synchronization and pinning control over F_p
├── generating_T_modulo_p/          # invertible row-stochastic matrices T over F_p
├── generating_graph_topologies/    # admissible graph topologies T^-1 E_0 T and their figures
├── .gitignore
├── LICENSE
└── README.md
```

## Getting started

The code needs Python 3.9 or newer with NumPy, Matplotlib 3.7 or newer and PyYAML:

```bash
git clone https://github.com/simonlehky/synchronization-of-multi-agent-systems-over-finite-fields.git
cd synchronization-of-multi-agent-systems-over-finite-fields
pip install numpy matplotlib pyyaml
```

Each script has its settings at the bottom and runs on its own, for example

```bash
python sync_over_finite_fields/sync_over_finite_fields.py
python generating_T_modulo_p/generating_T_modulo_p.py
python generating_graph_topologies/generating_graph_topologies.py
```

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

The code is released under the [BSD 3-Clause License](LICENSE).

© 2026 Šimon Lehký / Czech Technical University in Prague  
© 2026 Farnaz Adib Yaghmaie / Linköping University

See the header of each file for its authors and copyright holders.
