# %% [markdown]
# # Monolithic quantum error correction in the presence of distinguishability: numerics
#
# S. P. Jain, E. R. Hudson, W. C. Campbell, A. V. Gorshkov, V. V. Albert.
#
# This file regenerates every data figure of the Letter and its Supplemental Material (SM),
# and prints the numbers quoted in the text next to the values computed here.
#
# | output file                          | paper                                   |
# |--------------------------------------|-----------------------------------------|
# | `figs/KrausRanksPerStateNormalization.png` | Letter Fig. 2 (main panel; the insets are drawn by hand) |
# | `figs/tauVsDeltaGamma.png`           | Letter Fig. 3                           |
# | `figs/fidelityVsTime.png`            | SM Fig. S5.1                            |
# | `figs/tauVsOneGamma.png`             | SM Fig. S5.2 and its table of slopes    |
#
# The raw data behind each figure is written to `data/` as CSV.
#
# Run as a script (`python simulations.py`, add `--quick` for coarse grids) or cell by cell as a
# notebook. All quantities are in units of the decay rate: times in 1/gamma, Delta in gamma.

# %%
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import scipy.linalg
from sympy.physics.quantum.cg import CG

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figs")
DATA_DIR = os.path.join(HERE, "data")

# %% [markdown]
# ## 1. Channels: Lindbladian, superoperator, Choi matrix, Kraus operators
#
# Superoperators act on column-stacked density matrices, vec(A X B) = (B^T kron A) vec(X).
# The Choi matrix is C = sum_ij E(|i><j|) kron |i><j|, so a Kraus operator K appears in C as the
# row-major flattening of K. The canonical Kraus operators are the eigenvectors of C, and their
# weights w_k = Tr(K_k^dag K_k) are its eigenvalues.

# %%
def liouvillian(H, jumps):
    """Superoperator of drho/dt = -i[H, rho] + sum_L (L rho L^dag - {L^dag L, rho}/2)."""
    d = H.shape[0]
    eye = np.eye(d)
    sup = -1j * (np.kron(eye, H) - np.kron(H.T, eye))
    for L in jumps:
        LdL = L.conj().T @ L
        sup += np.kron(L.conj(), L) - 0.5 * (np.kron(eye, LdL) + np.kron(LdL.T, eye))
    return sup


def choi_matrix(t, H, jumps):
    """Choi matrix of the channel exp(t * Liouvillian)."""
    d = H.shape[0]
    S = scipy.linalg.expm(t * liouvillian(H, jumps))
    C = S.reshape(d, d, d, d).transpose(1, 3, 0, 2).reshape(d * d, d * d)
    return 0.5 * (C + C.conj().T)


def kraus_operators(t, H, jumps, atol=1e-8):
    """Canonical Kraus operators with weight above atol."""
    d = H.shape[0]
    weights, vecs = np.linalg.eigh(choi_matrix(t, H, jumps))
    keep = weights > atol
    return [np.sqrt(w) * v.reshape(d, d) for w, v in zip(weights[keep], vecs[:, keep].T)]


def effective_kraus_rank(t, H, jumps, atol=1e-8):
    """Number of canonical Kraus operators with weight above atol."""
    return int(np.sum(np.linalg.eigvalsh(choi_matrix(t, H, jumps)) > atol))


# %% [markdown]
# ## 2. Recovery fidelity
#
# Transpose-channel (Petz) recovery fidelity in the form of Zheng, Jiang et al.,
# PRL 132, 250602 (2024), arXiv:2401.02022. With vectors |v_{mu,l}> = K_l |mu_bar>, let
# M be their Gram matrix. Then F_tr = || Tr_logical sqrt(M) ||_F^2 / d_L^2.

# %%
def transpose_fidelity(kraus, codewords):
    """codewords: (d_L, d) array whose rows are the logical basis states."""
    codewords = np.asarray(codewords)
    d_L, R = len(codewords), len(kraus)
    v = np.array([[K @ mu for K in kraus] for mu in codewords])      # (d_L, R, d)
    v = v.reshape(d_L * R, -1)
    M = v.conj() @ v.T
    M = 0.5 * (M + M.conj().T)
    # M is positive semidefinite; take its square root by eigendecomposition. (scipy.linalg.sqrtm
    # can return a wrong branch for these nearly singular matrices.)
    w, U = np.linalg.eigh(M)
    sqrtM = (U * np.sqrt(np.clip(w, 0, None))) @ U.conj().T
    traced = np.trace(sqrtM.reshape(d_L, R, d_L, R), axis1=0, axis2=2)
    return float(np.linalg.norm(traced, "fro") ** 2 / d_L ** 2)


# %% [markdown]
# ## 3. Angular-momentum model
#
# Basis |J,m> for J_min <= J <= J_max, stored at index J^2 - J_min^2 + J + m. Restricting to a band
# of J is exact at zero temperature, since no transition raises J.
#
# * H_S = omega_0 sum_J J(J+1) P_J, with omega_0 = 1 (eta_J = J(J+1)).
# * H_Delta = Delta sum_{J,m} g(J) m |J,m><J,m|, with g(J) = J in the paper.
# * L_delta = sqrt(gamma) sum_{J,m} f(J) C^{J-1, m+delta}_{1, delta; J, m} |J-1, m+delta><J, m|,
#   with f(J) = sqrt((2J+1)/(2J-1)), so that every state with J >= 1 decays at total rate gamma.

# %%
def dim(J_max, J_min=0):
    return (J_max + 1) ** 2 - J_min ** 2


def index(J, m, J_min=0):
    return J ** 2 - J_min ** 2 + J + m


@lru_cache(maxsize=None)
def clebsch_gordan(j1, m1, j2, m2, j, m):
    return float(CG(j1, m1, j2, m2, j, m).doit())


def g_linear(J):
    """g(J) = J, the lift used throughout the paper."""
    return J


def g_rotational(J):
    """g(J) = J(J+1), the alternative lift of the robustness check in the Letter."""
    return J * (J + 1)


def hamiltonian(Delta, J_max, J_min=0, g=g_linear, omega_0=1.0):
    diag = [omega_0 * J * (J + 1) + Delta * g(J) * m
            for J in range(J_min, J_max + 1) for m in range(-J, J + 1)]
    return np.diag(np.array(diag, dtype=complex))


def jump_operators(gamma, J_max, J_min=0):
    """[L_{+1}, L_{-1}, L_0] for electric-dipole decay J -> J-1 at zero temperature."""
    d = dim(J_max, J_min)
    ops = []
    for delta in (1, -1, 0):
        L = np.zeros((d, d), dtype=complex)
        for J in range(max(1, J_min + 1), J_max + 1):
            f = np.sqrt((2 * J + 1) / (2 * J - 1))
            for m in range(-J, J + 1):
                if abs(m + delta) <= J - 1:
                    L[index(J - 1, m + delta, J_min), index(J, m, J_min)] = (
                        f * clebsch_gordan(1, delta, J, m, J - 1, m + delta))
        ops.append(np.sqrt(gamma) * L)
    return ops


def atomic_kraus(t, Delta, gamma, J_max, J_min=0, g=g_linear, atol=1e-8):
    return kraus_operators(t, hamiltonian(Delta, J_max, J_min, g),
                           jump_operators(gamma, J_max, J_min), atol)


def codeword(J, amplitudes, J_max, J_min=0):
    """State in manifold J with amplitudes[i] on m = -J + i."""
    v = np.zeros(dim(J_max, J_min), dtype=complex)
    v[index(J, -J, J_min): index(J, J, J_min) + 1] = amplitudes
    return v


# %% [markdown]
# ## 4. The four codes (End Matter)
#
# Each code sits in the smallest band of J that holds its codewords and everything they can decay
# to within one rank-1 transition chain relevant to recovery: (J_codewords, J_min).

# %%
s = np.sqrt
CODES = {
    #  label         J, J_min, |0_bar> amplitudes on m=-J..J,          |1_bar> amplitudes,                       colour
    "minimal":     (1, 0, [1, 0, 0],                                 [0, 0, 1],                                 "r"),
    "detection":   (2, 0, [s(1/2), 0, 0, 0, s(1/2)],                 [0, 0, 1, 0, 0],                           "black"),
    "Aydin–Barg":  (4, 2, [s(1/3), 0, 0, 0, 0, 0, s(2/3), 0, 0],     [0, 0, s(2/3), 0, 0, 0, 0, 0, -s(1/3)],    "g"),
    "Æ":           (5, 3, [0, 0, 0, s(5/7), 0, 0, 0, 0, 0, 0, s(2/7)], [s(2/7), 0, 0, 0, 0, 0, 0, s(5/7), 0, 0, 0], "b"),
}


def code_setup(label, J_min=None):
    J, J_min_default, a0, a1, _ = CODES[label]
    J_min = J_min_default if J_min is None else J_min
    return J, J_min, np.array([codeword(J, a0, J, J_min), codeword(J, a1, J, J_min)])


# %% [markdown]
# ## 5. Checking time
#
# tau(F_0) is the earliest time at which the transpose fidelity falls to F_0, found by bisection.
# `eps` is both the bracket width and an early-exit tolerance on |F - F_0|; eps = 1e-9 avoids
# visible steps in the fastest codes.

# %%
def bisect_decreasing(fn, target, low, high, eps=1e-9):
    assert fn(high) <= target <= fn(low), "target fidelity not reached in [low, high]"
    while high - low > eps:
        mid = 0.5 * (low + high)
        val = fn(mid)
        if abs(val - target) < eps:
            return mid
        if val < target:
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)


def checking_time(label, F0, Delta, gamma=1.0, g=g_linear, t_max=10.0, eps=1e-9):
    J, J_min, cw = code_setup(label)
    H = hamiltonian(Delta, J, J_min, g)
    Ls = jump_operators(gamma, J, J_min)
    return bisect_decreasing(lambda t: transpose_fidelity(kraus_operators(t, H, Ls), cw),
                             F0, 0.0, t_max, eps)


def _checking_time_task(args):
    return checking_time(*args)


def sweep(tasks, workers):
    if workers == 1:
        return [_checking_time_task(a) for a in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_checking_time_task, tasks, chunksize=1))


# %% [markdown]
# ## 6. Four-level model (Letter, SM Sec. S1, End Matter)
#
# H_Delta = Delta |3><3|, L = sqrt(gamma)(|2><0| + |3><1|), code span{|0>, |1>}.
# Closed form of the transpose fidelity (SM Sec. S1) and its short-time limit
# 1 - F_tr = gamma Delta^2 t^3 / 24 + O(t^4).

# %%
E4 = np.eye(4)


def four_level(Delta, gamma):
    H = Delta * np.outer(E4[3], E4[3]).astype(complex)
    L = np.sqrt(gamma) * (np.outer(E4[2], E4[0]) + np.outer(E4[3], E4[1])).astype(complex)
    return H, [L]


def four_level_fidelity_closed_form(t, Delta, gamma):
    return (((gamma**2 + Delta**2) * np.sinh(gamma * t) + gamma**2 * (np.cosh(gamma * t) - np.cos(Delta * t)))
            / ((gamma**2 + Delta**2) * (np.exp(gamma * t) - 1)))


def check_four_level():
    print("\n[four-level model]")
    worst = 0.0
    for Delta in (0, 0.1, 1, 10):
        H, Ls = four_level(Delta, 1.0)
        for t in np.linspace(0.01, 10, 60):
            num = transpose_fidelity(kraus_operators(t, H, Ls), E4[:2])
            worst = max(worst, abs(num - four_level_fidelity_closed_form(t, Delta, 1.0)))
    print(f"  max |numerical - closed-form F_tr| over Delta in (0, 0.1, 1, 10): {worst:.1e}")
    H, Ls = four_level(1.0, 1.0)
    t = 1e-2
    coeff = (1 - transpose_fidelity(kraus_operators(t, H, Ls), E4[:2])) / t**3
    print(f"  (1 - F_tr)/(gamma Delta^2 t^3) at t = {t}: {coeff:.5f}   (paper: 1/24 = {1/24:.5f})")
    ranks = {D: effective_kraus_rank(0.5, *four_level(D, 1.0)) for D in (0, 1)}
    print(f"  Kraus rank at t = 0.5: Delta = 0 -> {ranks[0]},  Delta = 1 -> {ranks[1]}   (paper: 2 -> 3)")


# %% [markdown]
# ## 7. Letter Fig. 2: effective Kraus rank versus time, J <= 2

# %%
def figure_kraus_rank(quick=False):
    times = np.logspace(-4, 2.6, 60 if quick else 200)
    Deltas = [100, 1, 0.1, 0]
    Ls = jump_operators(1.0, 2, 0)
    ranks = {D: [effective_kraus_rank(t, hamiltonian(D, 2, 0), Ls, atol=1e-8) for t in times]
             for D in Deltas}

    fig, ax = plt.subplots()
    for D in Deltas[:-1]:
        ax.plot(times, ranks[D], label=rf"$\Delta/\gamma = {D:g}$")
    ax.plot(times, ranks[0], "k:", label=r"$\Delta/\gamma = 0$")
    ax.set_xscale("log")
    ax.set_xlabel(r"time$(\gamma^{-1})$", fontsize=16)
    ax.set_ylabel("Kraus Rank", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.legend(fontsize=14, loc="upper left")
    save(fig, "KrausRanksPerStateNormalization")
    write_csv("KrausRanksPerStateNormalization", ["t"] + [f"rank_Delta={D:g}" for D in Deltas],
              [times] + [ranks[D] for D in Deltas])

    print("\n[Letter Fig. 2: effective Kraus rank, weight > 1e-8, J <= 2]")
    for D in Deltas:
        r = ranks[D]
        print(f"  Delta/gamma = {D:<5g} start {r[0]:2d}, max {max(r):2d}, end {r[-1]:2d}")
    print("  paper: nonzero Delta starts at 4, rises to 18, ends at 9")
    exact = {D: int(np.sum(np.linalg.eigvalsh(choi_matrix(1.0, hamiltonian(D, 2, 0), Ls)) > 1e-12))
             for D in (0, 1)}
    print(f"  exact rank at t = 1 (weight > 1e-12): Delta = 0 -> {exact[0]}, Delta = 1 -> {exact[1]}"
          "   (paper: 12 and 18)")


# %% [markdown]
# ## 8. Letter Fig. 3: checking time versus lifting strength

# %%
def figure_checking_time_vs_Delta(workers, quick=False):
    Deltas = np.logspace(-1.5, 3.2, 15 if quick else 60)
    F0 = 0.9999
    taus = {}
    for label in CODES:
        taus[label] = sweep([(label, F0, D) for D in Deltas], workers)

    fig, ax = plt.subplots()
    for label, (*_, colour) in CODES.items():
        ax.plot(Deltas, taus[label], color=colour, label=label)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\Delta/\gamma$", fontsize=14)
    ax.set_ylabel(r"$\tau(0.9999)(\gamma^{-1})$", fontsize=14)
    ax.legend()
    save(fig, "tauVsDeltaGamma")
    write_csv("tauVsDeltaGamma", ["Delta"] + [f"tau_{l}" for l in CODES],
              [Deltas] + [taus[l] for l in CODES])

    print("\n[Letter Fig. 3: checking time tau(0.9999), g(J) = J]")
    for label in CODES:
        print(f"  tau* ({label:11s}) = {taus[label][0]:.4g}   (smallest Delta/gamma = {Deltas[0]:.3g})")
    print_crossover(Deltas, taus, "paper: Æ ahead until Delta/gamma ~ 50, then Aydin–Barg marginally ahead")
    return Deltas, taus


def print_crossover(Deltas, taus, paper_note):
    ratio = np.array(taus["Aydin–Barg"]) / np.array(taus["Æ"])
    behind = np.nonzero(ratio > 1)[0]
    if len(behind):
        print(f"  Aydin–Barg first ahead of Æ at Delta/gamma = {Deltas[behind[0]]:.3g}; "
              f"largest lead {100 * (ratio.max() - 1):.1f}% at Delta/gamma = {Deltas[ratio.argmax()]:.3g}")
    else:
        print("  Æ ahead of Aydin–Barg over the whole range")
    print(f"  {paper_note}")


# %% [markdown]
# ## 9. Robustness check in the Letter: lift following the rotational energy, g(J) = J(J+1)

# %%
def check_rotational_lift(workers, quick=False):
    Deltas = np.logspace(-1.5, 3.2, 15 if quick else 60)
    taus = {label: sweep([(label, 0.9999, D, 1.0, g_rotational) for D in Deltas], workers)
            for label in ("Aydin–Barg", "Æ")}
    write_csv("tauVsDeltaGamma_rotationalLift", ["Delta", "tau_Aydin–Barg", "tau_Æ"],
              [Deltas, taus["Aydin–Barg"], taus["Æ"]])
    print("\n[robustness check: g(J) = J(J+1)]")
    print_crossover(Deltas, taus, "paper: crossover moves to Delta/gamma ~ 1, Aydin–Barg ahead by up to 20%")


# %% [markdown]
# ## 10. SM Fig. S5.1: fidelity of the Aydin–Barg code versus time, full ladder J = 0..4

# %%
def figure_fidelity_vs_time(quick=False):
    times = np.logspace(-4, 4, 40 if quick else 100)
    J, _, cw = code_setup("Aydin–Barg", J_min=0)
    Ls = jump_operators(1.0, J, 0)
    styles = [(100, "blue", "-"), (1, "orange", "-"), (0.1, "green", "-"), (0, "k", ":")]
    fids = {D: [transpose_fidelity(kraus_operators(t, hamiltonian(D, J, 0), Ls, atol=1e-9), cw)
                for t in times] for D, *_ in styles}

    fig, ax = plt.subplots()
    for D, colour, ls in styles:
        label = r"$\Delta/\gamma = 0$ (no lift)" if D == 0 else rf"$\Delta/\gamma = {D:g}$"
        ax.plot(times, fids[D], color=colour, linestyle=ls, label=label)
    ax.set_xscale("log")
    ax.set_xlabel(r"time$(\gamma^{-1})$", fontsize=16)
    ax.set_ylabel("fidelity", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.legend(fontsize=12, loc="lower left")
    save(fig, "fidelityVsTime")
    write_csv("fidelityVsTime", ["t"] + [f"F_Delta={D:g}" for D, *_ in styles],
              [times] + [fids[D] for D, *_ in styles])
    print("\n[SM Fig. S5.1: Aydin–Barg code, J = 0..4]")
    print(f"  long-time fidelity {fids[0][-1]:.6f}   (paper: plateau at 1/4)")


# %% [markdown]
# ## 11. SM Fig. S5.2: checking time versus error rate at Delta = 0, with linear fits

# %%
def figure_checking_time_vs_gamma(workers, quick=False):
    gammas = np.linspace(0.01, 1, 8 if quick else 20)
    F0 = 0.9999
    taus, fits = {}, {}
    for label in CODES:
        taus[label] = sweep([(label, F0, 0.0, gm, g_linear, 60.0) for gm in gammas], workers)
        fits[label] = np.polyfit(1 / gammas, taus[label], 1)

    fig, ax = plt.subplots()
    for label, (*_, colour) in CODES.items():
        m, b = fits[label]
        ax.plot(1 / gammas, taus[label], color=colour, label=label)
        ax.plot(1 / gammas, m / gammas + b, color=colour, linestyle="dotted", linewidth=3)
    ax.set_xlabel(r"$1/\gamma$", fontsize=16)
    ax.set_ylabel(r"$\tau(0.9999)(\gamma^{-1})$", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.legend()
    save(fig, "tauVsOneGamma")
    write_csv("tauVsOneGamma", ["gamma"] + [f"tau_{l}" for l in CODES],
              [gammas] + [taus[l] for l in CODES])

    paper = {"minimal": 1.3e-4, "detection": 2.0e-4, "Aydin–Barg": 0.020, "Æ": 0.026}
    print("\n[SM Fig. S5.2: fits tau = m/gamma + b at Delta = 0]")
    for label in CODES:
        m, b = fits[label]
        print(f"  {label:11s} m = {m:.3g}  b = {b:+.1e}   (paper table: {paper[label]:g})")
    print(f"  closed forms: minimal -ln(1 - 4(1-F0)/3) = {-np.log(1 - 4 * (1 - F0) / 3):.4g}, "
          f"detection ~ 2(1-F0) = {2 * (1 - F0):.4g}")


# %% [markdown]
# ## Output helpers and entry point

# %%
def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name + ".png")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {os.path.relpath(path, HERE)}")


def write_csv(name, header, columns):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, name + ".csv")
    np.savetxt(path, np.column_stack([np.asarray(c, dtype=float) for c in columns]),
               delimiter=",", header=",".join(header), comments="", fmt="%.10g", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="coarse grids, for a fast test run")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="processes for the checking-time sweeps (default: all cores)")
    parser.add_argument("--skip-robustness", action="store_true",
                        help="skip the g(J) = J(J+1) robustness sweep")
    args = parser.parse_args()

    check_four_level()
    figure_kraus_rank(args.quick)
    figure_fidelity_vs_time(args.quick)
    figure_checking_time_vs_gamma(args.workers, args.quick)
    figure_checking_time_vs_Delta(args.workers, args.quick)
    if not args.skip_robustness:
        check_rotational_lift(args.workers, args.quick)


if __name__ == "__main__":
    main()
