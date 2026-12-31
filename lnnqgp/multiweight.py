"""Multi-weight angular moments.

For F_k(u) = int dp p^k f(p, u) (k = 2: number, k = 3: energy, k > 3: harder weights),
free streaming in any uniaxial conformal flow gives *exactly*

    d_t F_k = -(k+1) theta/3 F_k + sigma S_k[F_k],
    S_k[F]  = -(k+1)(3u^2/2 - 1/2) F + (3/2) u (1-u^2) dF/du          (S_3 = S of kinetic.py)

so free streaming never mixes weights: each weight has its own kinematic matrix M^(k).
Only collisions couple weights - and they do so precisely when isotropisation is momentum
dependent (as in QCD). Writing F_k = F_k0 sum_l g^(k)_l P_l:

    d ln F_k0/dt = -(k+1) theta/3 + sigma (M^(k) g^(k))_0
    d g^(k)/dt   = sigma [ M^(k) g^(k) - (M^(k) g^(k))_0 g^(k) ] + collisions

The non-equilibrium "chemistry" of weight k is r_k = ln(F_k0 / F_k0^BE(T)), T from Landau
matching; using d ln eps/dt = -(4/3) theta - 2 sigma chi, theta drops out:

    d r_k/dt = sigma [ (M^(k) g^(k))_0 + (k+1) chi / 2 ] + collisions
"""
from __future__ import annotations

import os
from math import gamma

import numpy as np
from numpy.polynomial import legendre as npleg
from scipy.special import zeta

_HERE = os.path.dirname(__file__)


def kin_matrix(k: int, n_modes: int) -> np.ndarray:
    """M^(k)[l, m] for even l, m = 0, 2, ..., 2(n_modes-1)."""
    ells = 2 * np.arange(n_modes)
    lmax = int(ells[-1])
    u, w = npleg.leggauss(lmax + 8)
    P = np.array([npleg.legval(u, np.eye(l + 1)[l]) for l in ells])
    dP = np.array([npleg.legval(u, npleg.legder(np.eye(l + 1)[l])) for l in ells])
    S = -(k + 1) * (1.5 * u**2 - 0.5) * P + 1.5 * u * (1 - u**2) * dP
    return ((2 * ells + 1) / 2.0)[:, None] * (P * w) @ S.T


def rs_table(k: int, n_moments: int = 6, n_xi: int = 801) -> np.ndarray:
    """Moments g^(k)_l / 10 (l = 2..2 n_moments) of the RS family F_k ~ (1 + xi u^2)^(-(k+1)/2),
    sorted by g^(k)_2 / 10 (column 0). Cached on disk."""
    path = os.path.join(_HERE, f"rs_table_k{k}.npy")
    if os.path.exists(path):
        return np.load(path)
    y = np.linspace(np.log(0.003), np.log(2e3), n_xi)
    xi = np.exp(y) - 1
    u = np.linspace(-1, 1, 200001)
    Ps = [npleg.legval(u, np.eye(2 * (m + 1) + 1)[2 * (m + 1)]) for m in range(n_moments)]
    out = np.zeros((n_xi, n_moments))
    for i, x in enumerate(xi):
        F = (1 + x * u**2) ** (-(k + 1) / 2)
        F0 = np.trapezoid(F, u) / 2
        for m in range(n_moments):
            l = 2 * (m + 1)
            out[i, m] = (2 * l + 1) / 2 * np.trapezoid(Ps[m] * F, u) / F0 / 10
    out = out[np.argsort(out[:, 0])]
    np.save(path, out)
    return out


def be_moment(k: int, T):
    """int d^3p/(2pi)^3 p^(k-2) f_BE = Gamma(k+1) zeta(k+1) T^(k+1) / (2 pi^2)."""
    return gamma(k + 1) * zeta(k + 1) * np.asarray(T) ** (k + 1) / (2 * np.pi**2)


def be_gram(weights):
    """Equilibrium Bose-Einstein Gram matrix G for raw angular moments m_i = g^(k_i)_l / 10.

    In the equilibrium inner product <u, v> = int_0^inf dx x^2 f_BE(1+f_BE) u(x) v(x) (x = p/T),
    the linearised moment m_i = <phi_i, Phi> has test function phi_i(x) = alpha_i x^(k_i - 2) with
    alpha_i = 1 / (10 Gamma(k_i + 1) zeta(k_i + 1)). Thus
        G_ij = <phi_i, phi_j> = alpha_i alpha_j Gamma(k_i + k_j - 1) zeta(k_i + k_j - 2),
    and the free-streaming shear source c_2^(k_i) = -(k_i + 1)/10 satisfies c_2 = -(1/alpha_{k=3}) G e_{k=3}
    identically. A collision block K_l = G^{1/2} (L_l L_l^T) G^{-1/2} is therefore Onsager-symmetric and
    dissipative in the physical inner product, and yields a completely monotone shear kernel G(t) by construction.
    """
    ws = tuple(int(k) for k in weights)
    alpha = np.array([1.0 / (10.0 * gamma(k + 1) * zeta(k + 1)) for k in ws], dtype=np.float64)
    n = len(ws)
    G = np.zeros((n, n), dtype=np.float64)
    for i, ki in enumerate(ws):
        for j, kj in enumerate(ws):
            m = ki + kj - 2
            G[i, j] = alpha[i] * alpha[j] * gamma(m + 1) * zeta(m)
    w, V = np.linalg.eigh(G)
    G_half = (V * np.sqrt(w)) @ V.T
    G_inv_half = (V / np.sqrt(w)) @ V.T
    return G, G_half, G_inv_half, alpha


def be_gram_chem(weights):
    """Schur-complement equilibrium Gram matrix G_0 for chemistry neurons r_k (k != 3) at fixed energy (r_3 = 0)."""
    ws = tuple(int(k) for k in weights)
    G, _, _, _ = be_gram(ws)
    j3 = ws.index(3)
    oth = [i for i in range(len(ws)) if i != j3]
    G_oo = G[np.ix_(oth, oth)]
    G_o3 = G[oth, j3:j3 + 1]
    G0 = G_oo - (G_o3 @ G_o3.T) / G[j3, j3]
    G0 = 0.5 * (G0 + G0.T)
    w, V = np.linalg.eigh(G0)
    G0_half = (V * np.sqrt(w)) @ V.T
    G0_inv_half = (V / np.sqrt(w)) @ V.T
    return G0, G0_half, G0_inv_half


def moments_from_f(L, f, S, weights=(2, 3, 4, 5), n_ang=3):
    """From an LLQCD state (comoving f, scale S): for each weight k returns
    [r_k, g^(k)_2/10, ..., g^(k)_{2 n_ang}/10] (r_3 = 0 by Landau matching)."""
    eps, _, _, _ = L.moments(f, S)
    T = eps**0.25
    out = []
    for k in weights:
        Fu = (L.q ** (k - 2) * L.V) @ f * S ** (k + 1)       # int dq q^k f   per angular node
        F0 = L.norm * np.sum(L.wu * Fu)
        g = np.array([(2 * l + 1) / 2 * np.sum(L.wu * npleg.legval(L.u, np.eye(l + 1)[l]) * Fu)
                      for l in range(0, 2 * n_ang + 1, 2)])
        g = g / g[0]
        out.append(np.r_[np.log(F0 / be_moment(k, T)), g[1:] / 10])
    return np.array(out)                                    # (len(weights), 1 + n_ang)


def free_streaming_reference(flow, mw0, lneps0, chi_fun_unused=None, weights=(2, 3, 4, 5), n_modes=24, s_eval=None):
    """Exact multi-weight free streaming (no collisions) for validation. Returns g^(k)_2 and ln F_k0."""
    from scipy.integrate import solve_ivp
    Ms = [kin_matrix(k, n_modes) for k in weights]

    def rhs(s, y):
        a, ath, asg = flow.rates_s(s)
        out = []
        for i, k in enumerate(weights):
            lnF, g = y[i * (n_modes + 1)], y[i * (n_modes + 1) + 1:(i + 1) * (n_modes + 1)]
            Mg = Ms[i] @ g
            out.append(np.r_[-(k + 1) * ath / 3 + asg * Mg[0], asg * (Mg - Mg[0] * g)])
            out[-1][1] = 0.0
        return np.concatenate(out)

    return rhs, solve_ivp, Ms
