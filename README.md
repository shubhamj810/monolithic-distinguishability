# Monolithic quantum error correction in the presence of distinguishability

Code and data for the paper by Shubham P. Jain, Eric R. Hudson, Wesley C. Campbell,
Alexey V. Gorshkov and Victor V. Albert.

`simulations.py` regenerates every data figure in the Letter and its Supplemental Material, writes
the numbers behind each one to `data/`, and prints the values quoted in the text next to the
values it computes.

| file written | figure in the paper |
|---|---|
| `figs/KrausRanksPerStateNormalization.png` | Letter, Fig. 2 (main panel; the two insets were drawn by hand) |
| `figs/tauVsDeltaGamma.png` | Letter, Fig. 3 |
| `figs/fidelityVsTime.png` | Supplemental Material, Fig. S5.1 |
| `figs/tauVsOneGamma.png` | Supplemental Material, Fig. S5.2, with the fitted slopes of its table |

The script also checks the four-level model against its closed-form transpose fidelity and the
short-time law 1 - F = γΔ²t³/24, and reruns Fig. 3 with the lift proportional to J(J+1) instead
of J (the robustness check in the Letter).

## Running

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python simulations.py            # full grids, a few minutes on a laptop
.venv/bin/python simulations.py --quick    # coarse grids, under a minute
```

`--workers N` sets the number of processes for the checking-time sweeps (default: all cores),
and `--skip-robustness` drops the J(J+1) sweep. The file is split into `# %%` cells, so it also
opens as a notebook in VS Code or with Jupytext.

Tested with Python 3.13, NumPy 2.5, SciPy 1.18, SymPy 1.14 and Matplotlib 3.11.

## What the code computes

The noise is electric-dipole spontaneous emission at zero temperature in a ladder of
angular-momentum manifolds |J, m⟩. The jump operators are

L_δ = √γ Σ_{J,m} f(J) C^{J−1, m+δ}_{1, δ; J, m} |J−1, m+δ⟩⟨J, m|,  δ ∈ {0, ±1},

with f(J) = √((2J+1)/(2J−1)), so that every state with J ≥ 1 decays at total rate γ. The
Hamiltonian is H = Σ_{J,m} [J(J+1) + Δ J m] |J, m⟩⟨J, m|, where Δ is the degeneracy-lifting
strength. For each time t the script exponentiates the Lindbladian, forms the Choi matrix, and
reads off the canonical Kraus operators from its eigendecomposition. Codes are scored by the
transpose-channel (Petz) recovery fidelity, computed as in G. Zheng et al., Phys. Rev. Lett.
132, 250602 (2024). The checking time τ(F₀) is the time at which this fidelity falls to
F₀ = 0.9999, found by bisection.

The four codes (minimal, detection, Aydin–Barg and Æ) are defined in the End Matter of the
Letter and in the `CODES` table of `simulations.py`.

## Citation

If you use this code, please cite the paper:

S. P. Jain, E. R. Hudson, W. C. Campbell, A. V. Gorshkov and V. V. Albert, arXiv:2609.26946 (2026).

## License

The code is released under the MIT License (see `LICENSE`).
