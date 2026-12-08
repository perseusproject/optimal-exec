"""Model parameters, task presets and output paths.

Model (Projet 5): inventory dq = v dt, price dS = Γ v dt + L dW with Σ = L Lᵀ,
execution price S + η v. The trader maximises

    J(v) = E[ ∫₀ᵀ ( qᵀΓv − Σᵢ ηᵢ |vᵢ|^{1+φ} − (γ/2) qᵀΣq ) dt − A |q_T|² ].

Defaults from the subject: T = 1, σᵢ = 1, ηᵢ = 0.1, φ = 1, Γ = 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# Reproducibility and output paths
# --------------------------------------------------------------------------- #

SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
RAW_DIR = RESULTS_DIR / "raw"  # per-job results (cache, resumable runs)

# Large terminal penalty used when a finite A is needed (simulation, PINN).
DEFAULT_A = 1e3


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StochasticLiquidity:
    """η_t = η̄ exp(Y_t), dY_t = −β Y_t dt + ν dB_t (T3), B independent of W."""

    eta_bar: float = 0.1
    beta: float = 2.0
    nu: float = 1.0
    y0: float = 0.0


@dataclass(frozen=True)
class ExecParams:
    """Parameters of the execution problem in dimension d = len(q0).

    `eta` holds the diagonal of η. With `liquidity` set (d = 1 only), η is
    replaced by η̄ e^{Y_t} and `eta` is ignored. `A = math.inf` means the hard
    constraint q_T = 0 (closed forms only). `q_bound` is the position
    constraint |qᵢ| ≤ q_bound of T4, enforced by the solver's parametrisation.
    `q_min` is a lower bound per asset, qᵢ ≥ q_minᵢ (−inf: none), e.g. the
    short-sale limit q₂ ≥ −c of D2; enforced like `q_bound` by projection.
    """

    q0: tuple[float, ...] = (1.0,)
    T: float = 1.0
    sigma: tuple[float, ...] = (1.0,)
    eta: tuple[float, ...] = (0.1,)
    rho: float = 0.0
    phi: float = 1.0
    gamma: float = 0.8
    A: float = DEFAULT_A
    Gamma: tuple[tuple[float, ...], ...] | None = None
    liquidity: StochasticLiquidity | None = None
    q_bound: float | None = None
    q_min: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        d = len(self.q0)
        if len(self.sigma) != d or len(self.eta) != d:
            raise ValueError("q0, sigma and eta must have the same length")
        if self.rho != 0.0 and d != 2:
            raise ValueError("rho is only defined for d = 2")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must lie in (-1, 1)")
        if self.Gamma is not None and np.shape(self.Gamma) != (d, d):
            raise ValueError("Gamma must be a d x d matrix")
        if self.liquidity is not None and d != 1:
            raise ValueError("stochastic liquidity is only implemented for d = 1")
        if self.q_min is not None and len(self.q_min) != d:
            raise ValueError("q_min must have one entry per asset")
        if self.phi <= 0 or self.T <= 0 or self.gamma < 0 or self.A < 0:
            raise ValueError("need phi > 0, T > 0, gamma >= 0, A >= 0")

    # -- derived quantities ------------------------------------------------- #

    @property
    def d(self) -> int:
        return len(self.q0)

    @property
    def q0_vec(self) -> np.ndarray:
        return np.asarray(self.q0, dtype=float)

    @property
    def sigma_vec(self) -> np.ndarray:
        return np.asarray(self.sigma, dtype=float)

    @property
    def eta_vec(self) -> np.ndarray:
        if self.liquidity is not None:
            return np.full(self.d, self.liquidity.eta_bar)
        return np.asarray(self.eta, dtype=float)

    @property
    def corr(self) -> np.ndarray:
        c = np.eye(self.d)
        if self.d == 2:
            c[0, 1] = c[1, 0] = self.rho
        return c

    @property
    def Sigma(self) -> np.ndarray:
        s = self.sigma_vec
        return self.corr * np.outer(s, s)

    @property
    def Gamma_mat(self) -> np.ndarray:
        if self.Gamma is None:
            return np.zeros((self.d, self.d))
        return np.asarray(self.Gamma, dtype=float)

    @property
    def k(self) -> float:
        """Almgren–Chriss urgency k = sqrt(γσ²/2η), d = 1 only."""
        if self.d != 1:
            raise ValueError("k is defined for d = 1; use closed_form.lq_modes")
        return math.sqrt(self.gamma * self.sigma[0] ** 2 / (2 * self.eta_vec[0]))

    def with_(self, **changes) -> ExecParams:
        return replace(self, **changes)


# --------------------------------------------------------------------------- #
# Task presets (values from the subject)
# --------------------------------------------------------------------------- #

T1_GAMMAS: tuple[float, ...] = (0.05, 0.8, 5.0)  # kT = 0.5, 2, 5
T1_AS: tuple[float, ...] = (1.0, 10.0, 1e2, 1e3, 1e4)
T2_RHOS: tuple[float, ...] = (0.0, 0.5, 0.9)
T4_CIRCLE_J = 0.58  # order of magnitude given by the subject


def t1_params(gamma: float, A: float = DEFAULT_A) -> ExecParams:
    return ExecParams(q0=(1.0,), gamma=gamma, A=A)


def t2_params(rho: float, A: float = DEFAULT_A) -> ExecParams:
    return ExecParams(
        q0=(1.0, 0.0), sigma=(1.0, 1.0), eta=(0.1, 0.01), rho=rho, gamma=0.8, A=A
    )


def t3_params(A: float = DEFAULT_A, liquidity: StochasticLiquidity | None = None) -> ExecParams:
    return ExecParams(
        q0=(1.0,),
        phi=0.5,
        gamma=0.8,
        A=A,
        liquidity=StochasticLiquidity() if liquidity is None else liquidity,
    )


def t4_params(
    symmetric: bool = False, q_bound: float | None = 1.0, A: float = DEFAULT_A
) -> ExecParams:
    """Cross impact. The symmetric variant uses the symmetric part (Γ + Γᵀ)/2."""
    Gamma = ((1.0, 1.0), (1.0, 1.0)) if symmetric else ((1.0, 2.0), (0.0, 1.0))
    return ExecParams(
        q0=(0.0, 0.0),
        sigma=(1.0, 1.0),
        eta=(0.1, 0.1),
        gamma=0.01,
        A=A,
        Gamma=Gamma,
        q_bound=q_bound,
    )
