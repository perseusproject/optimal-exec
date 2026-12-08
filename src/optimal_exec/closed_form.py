"""Reference solutions: Almgren–Chriss (T1), multi-asset LQ (T2), circle (T4).

All functions are numpy-only and assume φ = 1, Γ = 0 and deterministic η
(except `path_objective`, which evaluates any deterministic path).

d = 1 (T1). With V(t, q) = −h(t) q², the HJB
    ∂ₜV + (∂_qV)²/(4η) − ½γσ²q² = 0,   V(T, q) = −A q²
reduces to the Riccati equation h′ = h²/η − ηk², h(T) = A, k = √(γσ²/2η).
Its solution, for x = A/(ηk):
    x > 1: h = ηk coth(k(T−t) + c),  c = artanh(1/x)   (c = 0 when A = ∞)
    x < 1: h = ηk tanh(k(T−t) + c),  c = artanh(x)
    x = 1: h = ηk
The feedback is v = −h q/η, so
    q_t = q₀ sinh(k(T−t) + c)/sinh(kT + c)   (x > 1),
which tends to the subject's q₀ sinh(k(T−t))/sinh(kT) as A → ∞.

d ≥ 1 (T2). With V = −qᵀH(t)q: H′ = Hη⁻¹H − ½γΣ, H(T) = A·I, v = −η⁻¹Hq.
For A = ∞, the change of variable x = η^{1/2} q decouples the problem along
the eigenvectors U of S = η^{-1/2} Σ η^{-1/2} = U diag(λ) Uᵀ, with rates
k_j = √(γλ_j/2): each mode is a scalar Almgren–Chriss problem.
For A < ∞, P = H⁻¹ solves the non-stiff ODE P′ = −η⁻¹ + ½γ PΣP, P(T) = I/A.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp

from .config import ExecParams

_RTOL = 1e-11
_ATOL = 1e-13


def _check_lq(params: ExecParams) -> None:
    if params.phi != 1.0:
        raise ValueError("closed forms need phi = 1")
    if np.any(params.Gamma_mat != 0.0):
        raise ValueError("closed forms need Gamma = 0")
    if params.liquidity is not None:
        raise ValueError("closed forms need deterministic liquidity")
    if params.q_min is not None and np.isfinite(params.q_min).any():
        raise ValueError("closed forms ignore the position floor q_min; "
                         "use deterministic.best_floored_schedule")


# --------------------------------------------------------------------------- #
# d = 1: Almgren–Chriss with a finite or infinite terminal penalty
# --------------------------------------------------------------------------- #


def _ac_branch(params: ExecParams) -> tuple[str, float]:
    """Which form h takes ('coth', 'tanh', 'const', 'nok') and its shift c."""
    _check_lq(params)
    if params.d != 1:
        raise ValueError("Almgren–Chriss closed form is for d = 1")
    eta, k, A = params.eta_vec[0], params.k, params.A
    if k == 0.0:
        return "nok", 0.0
    if math.isinf(A):
        return "coth", 0.0
    x = A / (eta * k)
    if math.isclose(x, 1.0, rel_tol=1e-12):
        return "const", 0.0
    if x > 1.0:
        return "coth", math.atanh(1.0 / x)
    return "tanh", math.atanh(x)


def ac_h(t, params: ExecParams) -> np.ndarray:
    """h(t) with V(t, q) = −h(t) q². Infinite at t = T when A = ∞."""
    t = np.asarray(t, dtype=float)
    eta, A, T = params.eta_vec[0], params.A, params.T
    kind, c = _ac_branch(params)
    tau = T - t
    if kind == "nok":  # γ = 0: h′ = h²/η
        with np.errstate(divide="ignore"):
            return eta / tau if math.isinf(A) else eta * A / (eta + A * tau)
    k = params.k
    if kind == "const":
        return np.full_like(t, eta * k)
    if kind == "tanh":
        return eta * k * np.tanh(k * tau + c)
    with np.errstate(divide="ignore"):
        return eta * k / np.tanh(k * tau + c)


def ac_inventory(t, params: ExecParams) -> np.ndarray:
    """Optimal inventory q*(t)."""
    t = np.asarray(t, dtype=float)
    q0, eta, A, T = params.q0[0], params.eta_vec[0], params.A, params.T
    kind, c = _ac_branch(params)
    tau = T - t
    if kind == "nok":
        if math.isinf(A):
            return q0 * tau / T
        return q0 * (eta + A * tau) / (eta + A * T)
    k = params.k
    if kind == "const":
        return q0 * np.exp(-k * t)
    if kind == "tanh":
        return q0 * np.cosh(k * tau + c) / np.cosh(k * T + c)
    return q0 * np.sinh(k * tau + c) / np.sinh(k * T + c)


def ac_speed(t, params: ExecParams) -> np.ndarray:
    """Optimal trading speed v*(t) = dq*/dt (finite at t = T even if A = ∞)."""
    t = np.asarray(t, dtype=float)
    q0, eta, A, T = params.q0[0], params.eta_vec[0], params.A, params.T
    kind, c = _ac_branch(params)
    tau = T - t
    if kind == "nok":
        rate = 1.0 / T if math.isinf(A) else A / (eta + A * T)
        return np.full_like(t, -q0 * rate)
    k = params.k
    if kind == "const":
        return -k * ac_inventory(t, params)
    if kind == "tanh":
        return -q0 * k * np.sinh(k * tau + c) / np.cosh(k * T + c)
    return -q0 * k * np.cosh(k * tau + c) / np.sinh(k * T + c)


def ac_value(t, q, params: ExecParams) -> np.ndarray:
    """Value function V(t, q) = −h(t) q²."""
    return -ac_h(t, params) * np.asarray(q, dtype=float) ** 2


def ac_objective(params: ExecParams) -> float:
    """Optimal objective J* = V(0, q₀)."""
    return float(ac_value(0.0, params.q0[0], params))


# --------------------------------------------------------------------------- #
# d ≥ 1: linear-quadratic problem (cross hedging, T2)
# --------------------------------------------------------------------------- #


def lq_modes(params: ExecParams) -> tuple[np.ndarray, np.ndarray]:
    """Rates k_j (ascending) and eigenvectors U of S = η^{-1/2} Σ η^{-1/2}."""
    _check_lq(params)
    isq = 1.0 / np.sqrt(params.eta_vec)
    S = isq[:, None] * params.Sigma * isq[None, :]
    lam, U = np.linalg.eigh(S)
    k = np.sqrt(params.gamma * np.clip(lam, 0.0, None) / 2.0)
    return k, U


def _ratio_sinh(k: np.ndarray, tau: np.ndarray, T: float) -> np.ndarray:
    """sinh(k τ)/sinh(k T), with the k → 0 limit τ/T. Shape (len τ, len k)."""
    tau = tau[:, None]
    out = np.empty((tau.shape[0], k.size))
    small = k < 1e-12
    out[:, small] = tau / T
    kk = k[~small]
    out[:, ~small] = np.sinh(kk * tau) / np.sinh(kk * T)
    return out


def _dratio_sinh(k: np.ndarray, tau: np.ndarray, T: float) -> np.ndarray:
    """d/dt of sinh(k(T−t))/sinh(kT) = −k cosh(kτ)/sinh(kT); limit −1/T."""
    tau = tau[:, None]
    out = np.empty((tau.shape[0], k.size))
    small = k < 1e-12
    out[:, small] = -1.0 / T
    kk = k[~small]
    out[:, ~small] = -kk * np.cosh(kk * tau) / np.sinh(kk * T)
    return out


def _riccati_P(params: ExecParams):
    """Dense solution of P′ = −η⁻¹ + ½γ PΣP, P(T) = I/A (A finite), P = H⁻¹."""
    d, T, A = params.d, params.T, params.A
    inv_eta = np.diag(1.0 / params.eta_vec)
    Sigma, g = params.Sigma, params.gamma

    def rhs(_, p):
        P = p.reshape(d, d)
        return (-inv_eta + 0.5 * g * P @ Sigma @ P).ravel()

    sol = solve_ivp(
        rhs, (T, 0.0), (np.eye(d) / A).ravel(), method="DOP853",
        rtol=_RTOL, atol=_ATOL, dense_output=True,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return lambda t: sol.sol(t).reshape(d, d)


def lq_H(t: float, params: ExecParams) -> np.ndarray:
    """Matrix H(t) with V(t, q) = −qᵀH(t)q."""
    if math.isinf(params.A):
        if t >= params.T:
            raise ValueError("H(T) is infinite when A = inf")
        k, U = lq_modes(params)
        tau, T = params.T - t, params.T
        g = np.where(k < 1e-12, 1.0 / tau, k / np.tanh(np.maximum(k, 1e-300) * tau))
        G = U @ np.diag(g) @ U.T
        sq = np.sqrt(params.eta_vec)
        return sq[:, None] * G * sq[None, :]
    return np.linalg.inv(_riccati_P(params)(t))


def lq_inventory(t, params: ExecParams) -> tuple[np.ndarray, np.ndarray]:
    """Optimal inventory q*(t) and speed v*(t), each of shape (len t, d)."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    q0, T = params.q0_vec, params.T
    if math.isinf(params.A):
        k, U = lq_modes(params)
        sq = np.sqrt(params.eta_vec)
        x0 = U.T @ (sq * q0)  # modal coordinates of x = η^{1/2} q
        tau = T - t
        q = (_ratio_sinh(k, tau, T) * x0) @ U.T / sq
        v = (_dratio_sinh(k, tau, T) * x0) @ U.T / sq
        return q, v

    P = _riccati_P(params)
    inv_eta = 1.0 / params.eta_vec

    def rhs(s, q):
        return -inv_eta * np.linalg.solve(P(s), q)

    sol = solve_ivp(rhs, (0.0, T), q0, method="DOP853", rtol=_RTOL, atol=_ATOL,
                    t_eval=np.clip(t, 0.0, T), dense_output=False)
    if not sol.success:
        raise RuntimeError(sol.message)
    q = sol.y.T
    v = np.stack([rhs(s, qs) for s, qs in zip(t, q)])
    return q, v


def lq_objective(params: ExecParams) -> float:
    """Optimal objective J* = −q₀ᵀ H(0) q₀."""
    q0 = params.q0_vec
    return float(-q0 @ lq_H(0.0, params) @ q0)


# --------------------------------------------------------------------------- #
# Discrete-time optimum on the Euler grid (reference for the policy network)
# --------------------------------------------------------------------------- #


def lq_discrete(params: ExecParams, n_steps: int) -> dict[str, np.ndarray | float]:
    """Exact optimum of the Euler-discretised problem used by `model.simulate`.

        max Σᵢ h [ −vᵢᵀηvᵢ − (γ/2) qᵢᵀΣqᵢ ] − A|q_N|²,   q_{i+1} = qᵢ + h vᵢ.

    Backward Riccati recursion with value −qᵀPᵢq, P_N = A·I:
        Kᵢ = (η + h P_{i+1})⁻¹ P_{i+1},  vᵢ = −Kᵢ qᵢ,  Mᵢ = I − h Kᵢ,
        Pᵢ = h ((γ/2)Σ + Kᵢᵀ η Kᵢ) + Mᵢᵀ P_{i+1} Mᵢ.
    The gap J_N* − J* is the time-discretisation error; J_policy − J_N* is
    the optimisation error of the network.
    """
    _check_lq(params)
    if math.isinf(params.A):
        raise ValueError("the discrete problem needs a finite A")
    d, h = params.d, params.T / n_steps
    eta = np.diag(params.eta_vec)
    run = 0.5 * params.gamma * params.Sigma
    P = params.A * np.eye(d)
    Ks = []
    for _ in range(n_steps):
        K = np.linalg.solve(eta + h * P, P)
        M = np.eye(d) - h * K
        P = h * (run + K.T @ eta @ K) + M.T @ P @ M
        P = 0.5 * (P + P.T)
        Ks.append(K)
    Ks.reverse()
    q = np.empty((n_steps + 1, d))
    v = np.empty((n_steps, d))
    q[0] = params.q0_vec
    for i, K in enumerate(Ks):
        v[i] = -K @ q[i]
        q[i + 1] = q[i] + h * v[i]
    q0 = params.q0_vec
    return {"t": np.linspace(0.0, params.T, n_steps + 1), "q": q, "v": v,
            "J": float(-q0 @ P @ q0)}


# --------------------------------------------------------------------------- #
# Deterministic paths (T4 benchmark, sanity checks)
# --------------------------------------------------------------------------- #


def path_objective(t, q, v, params: ExecParams) -> float:
    """J of a deterministic path (deterministic η), trapezoidal rule.

    t: (n,), q and v: (n, d). If A = ∞ the terminal penalty is 0 when
    q_T = 0 and −∞ otherwise.
    """
    t, q, v = np.asarray(t, float), np.atleast_2d(q), np.atleast_2d(v)
    eta, phi = params.eta_vec, params.phi
    gain = np.einsum("ni,ij,nj->n", q, params.Gamma_mat, v)
    temp = (eta * np.abs(v) ** (1.0 + phi)).sum(axis=1)
    risk = 0.5 * params.gamma * np.einsum("ni,ij,nj->n", q, params.Sigma, q)
    running = float(np.trapezoid(gain - temp - risk, t))
    qT2 = float(q[-1] @ q[-1])
    if math.isinf(params.A):
        return running if qT2 < 1e-20 else -math.inf
    return running - params.A * qT2


def circle_path(t, direction: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """q_t = ½(cos 2πt − 1, ± sin 2πt) and its speed (T4 benchmark, T = 1)."""
    t = np.asarray(t, dtype=float)
    w = 2.0 * np.pi
    q = 0.5 * np.stack([np.cos(w * t) - 1.0, direction * np.sin(w * t)], axis=1)
    v = 0.5 * w * np.stack([-np.sin(w * t), direction * np.cos(w * t)], axis=1)
    return q, v


def circle_objective_exact(params: ExecParams, direction: int = 1) -> float:
    """Closed form of J on the circle (T = 1, φ = 1, Σ with unit vols).

    Impact gain = ∮ qᵀΓ dq = (Γ₁₂ − Γ₂₁)/2 · 2·(signed area) = ±(Γ₁₂ − Γ₂₁) π/4,
    temporary cost = (η₁ + η₂) π²/2, risk = (γ/2) · ½ · (avg of |q|² weighted by Σ).
    """
    G = params.Gamma_mat
    gain = direction * (G[0, 1] - G[1, 0]) * math.pi / 4.0
    eta = params.eta_vec
    temp = (eta[0] + eta[1]) * math.pi**2 / 2.0
    # E_t[q qᵀ] over one period: q1² → 3/8, q2² → 1/8, q1 q2 → 0
    S = params.Sigma
    risk = 0.5 * params.gamma * (S[0, 0] * 3.0 / 8.0 + S[1, 1] * 1.0 / 8.0)
    return gain - temp - risk
