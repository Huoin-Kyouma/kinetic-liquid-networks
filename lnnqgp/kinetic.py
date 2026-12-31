"""Ground truth: conformal Boltzmann equation in the relaxation-time approximation
(RTA) for an arbitrary uniaxial flow, solved as a Legendre moment hierarchy.

Let F(u, t) = int p^3 dp f(p, u, t) be the energy density per unit solid angle
(u = cosine of the angle to the special axis). For massless particles

    dF/dt = -(4/3) theta F
            + sigma [ (2 - 6u^2) F + (3/2) u (1-u^2) dF/du ]
            - (F - eps)/tau_R,                    tau_R = 5 (eta/s) / T,  T = eps^(1/4)

Writing F = eps * sum_l g_l P_l(u) (even l, g_0 = 1) gives

    d ln eps / dt = -(4/3) theta + sigma (M g)_0
    d g / dt      = sigma [ M g - (M g)_0 g ] - (g - e_0) / tau_R

This is *exactly* a liquid-time-constant (LTC) network: each "neuron" g_l relaxes
with the physical time constant tau_R, and the input sigma(t) gates both a
synaptic drive (M g) and an extra conductance -(M g)_0 g_l. The observable is

    chi = (P_s - eps/3) / (eps + P) = g_2 / 10      (P_s = pressure along the axis)
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre as npleg
from scipy.integrate import solve_ivp

from .flows import Flow


def _legendre_vals(lmax: int, u: np.ndarray):
    """P_l(u) and P_l'(u) for l = 0..lmax, shape (lmax+1, len(u))."""
    P = np.zeros((lmax + 1, len(u)))
    dP = np.zeros_like(P)
    for l in range(lmax + 1):
        c = np.zeros(l + 1)
        c[l] = 1.0
        P[l] = npleg.legval(u, c)
        dP[l] = npleg.legval(u, npleg.legder(c))
    return P, dP


class Hierarchy:
    """Truncated Legendre hierarchy with n_modes even moments (l = 0, 2, ...)."""

    def __init__(self, n_modes: int = 32, kernel: str = "rta", beta: float = 0.5, gamma: float = 0.2):
        self.n = n_modes
        self.ells = 2 * np.arange(n_modes)
        self.kernel = kernel
        self.R, self.gamma = collision_matrix(self.ells, kernel, beta, gamma)
        self.rates = np.diag(self.R).copy()
        # Choose the microscopic rate so that the *physical* shear viscosity is eta/s:
        # chi_NS = -(2/5) sigma tau_R (R^-1)_{22}  ->  scale tau_R by 1/(R^-1)_{22}
        Rinv = np.linalg.inv(self.R[1:, 1:])
        self.tau_scale = 1.0 / Rinv[0, 0]
        lmax = int(self.ells[-1])
        u, w = npleg.leggauss(lmax + 8)
        P, dP = _legendre_vals(lmax, u)
        Pe, dPe = P[self.ells], dP[self.ells]
        S = (2 - 6 * u**2) * Pe + 1.5 * u * (1 - u**2) * dPe  # S[P_m](u)
        norm = (2 * self.ells + 1) / 2.0
        self.M = norm[:, None] * (Pe * w) @ S.T   # M[l, m]
        self.u, self.w, self.Pe = u, w, Pe

    # ------------------------------------------------------------------ ICs
    def rs_initial(self, xi0: float) -> np.ndarray:
        """Romatschke-Strickland anisotropic initial state, normalised g_0 = 1."""
        F = (1.0 + xi0 * self.u**2) ** -2
        g = ((2 * self.ells + 1) / 2.0) * ((self.Pe * self.w) @ F)
        return g / g[0]

    def project(self, Ffun):
        """Normalised Legendre moments of an arbitrary angular energy distribution F(u)."""
        F = Ffun(self.u)
        g = ((2 * self.ells + 1) / 2.0) * ((self.Pe * self.w) @ F)
        return g / g[0]

    # ------------------------------------------------------------------ RHS
    def rhs(self, s, y, flow: Flow, eta_s):
        lneps, g = y[0], y[1:]
        a, ath, asg = flow.rates_s(s)
        T = np.exp(0.25 * lneps)
        tauR = tau_R(T, eta_s) * self.tau_scale
        Mg = self.M @ g
        dlneps = -(4.0 / 3.0) * ath + asg * Mg[0]
        enh = 1.0 + self.gamma * (g[1]) ** 2          # (10 chi)^2 = g_2^2
        dg = asg * (Mg - Mg[0] * g) - a * enh * (self.R @ (g - np.eye(self.n)[0])) / tauR
        dg[0] = 0.0
        return np.concatenate([[dlneps], dg])

    def solve(self, flow: Flow, eta_s: float, T0: float, xi0, s_eval: np.ndarray,
              rtol: float = 1e-8, atol: float = 1e-10):
        g0 = self.rs_initial(xi0) if np.isscalar(xi0) else self.project(xi0)
        y0 = np.concatenate([[4 * np.log(T0)], g0])
        sol = solve_ivp(self.rhs, (flow.s0, flow.s1), y0, t_eval=s_eval, method="BDF",
                        args=(flow, eta_s), rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(sol.message)
        lneps = sol.y[0]
        g = sol.y[1:]
        chi = g[1] / 10.0
        T = np.exp(0.25 * lneps)
        return dict(s=sol.t, lneps=lneps, chi=chi, g=g, T=T, tauR=tau_R(T, eta_s))


# ---------------------------------------------------------------------- utils
def kernel_rates(ells, kernel="rta"):
    """Relaxation rate of moment l in units of 1/tau_R.

    rta : every moment relaxes at 1/tau_R (Anderson-Witting RTA).
    diff: angular-diffusion (Fokker-Planck on the momentum sphere, the small-angle
          limit relevant for QCD): rate_l = l(l+1)/6, normalised so the shear
          moment l=2 relaxes at 1/tau_R (same eta/s), but non-hydro moments decay
          faster - a different microscopic theory with the same first-order transport.
    """
    ells = np.asarray(ells, dtype=float)
    if kernel == "rta":
        r = np.ones_like(ells)
    elif kernel == "diff":
        r = ells * (ells + 1) / 6.0
    else:
        raise ValueError(kernel)
    r[ells == 0] = 0.0
    return r


def collision_matrix(ells, kernel="rta", beta=0.5, gamma=0.2):
    """Linearised collision matrix R (in units of 1/tau_R) and nonlinear enhancement gamma.

    rta, diff: diagonal (harmonic-diagonal kernels), gamma = 0.
    coupled  : *non-diagonal and nonlinear* - neighbouring angular harmonics are coupled,
               R = I + beta * L, L the tridiagonal nearest-neighbour Laplacian on l = 2, 4, ... with diagonal
               (2, 2, ..., 2, 1) (the l=2 row keeps the coupling to the conserved l=0 mode, which is dropped), so R
               is symmetric positive definite,
               and the rate is enhanced by (1 + gamma (10 chi)^2): anisotropic plasmas isotropise
               faster, as with plasma instabilities in QCD. Breaks the premise of the Proposition.
    """
    n = len(ells)
    if kernel in ("rta", "diff"):
        return np.diag(kernel_rates(ells, kernel)), 0.0
    if kernel != "coupled":
        raise ValueError(kernel)
    m = n - 1
    L = 2 * np.eye(m) - np.eye(m, k=1) - np.eye(m, k=-1)
    L[-1, -1] = 1.0
    R = np.zeros((n, n))
    R[1:, 1:] = np.eye(m) + beta * L
    return R, gamma


def eta_over_s(T, eta_s):
    return eta_s(T) if callable(eta_s) else eta_s


def tau_R(T, eta_s):
    return 5.0 * eta_over_s(T, eta_s) / T


def eta_s_T(T, lo=0.12, slope=0.15, T1=1.0):
    """Temperature-dependent eta/s with a minimum at T1 (breaks conformal scaling)."""
    return lo + slope * np.log(T / T1) ** 2


def chi_to_ratio(chi):
    """P_s / P for a conformal system."""
    return 1.0 + 4.0 * np.asarray(chi)


def xi_to_chi(xi0: float, hier: Hierarchy | None = None) -> float:
    hier = hier or Hierarchy(16)
    return hier.rs_initial(xi0)[1] / 10.0


def rs_moment_table(n_moments: int = 6, n_xi: int = 2001):
    """Legendre moments g_l/10 (l = 2, 4, ..., 2 n_moments) of the Romatschke-Strickland
    family F ~ (1 + xi u^2)^-2, tabulated against chi = g_2/10 (increasing)."""
    from numpy.polynomial import legendre as L
    y = np.linspace(np.log(0.003), np.log(2e3), n_xi)
    xi = np.exp(y) - 1
    u = np.linspace(-1, 1, 400001)
    out = np.zeros((n_xi, n_moments))
    for k, x in enumerate(xi):
        F = (1 + x * u**2) ** -2
        F0 = np.trapezoid(F, u) / 2
        for m in range(n_moments):
            l = 2 * (m + 1)
            c = np.zeros(l + 1); c[l] = 1
            out[k, m] = (2 * l + 1) / 2 * np.trapezoid(L.legval(u, c) * F, u) / F0 / 10
    order = np.argsort(out[:, 0])
    return out[order]


# ---------------------------------------------------------------------- non-RS initial states
def rs_F(xi):
    """RS angular energy distribution with unit energy."""
    from numpy.polynomial import legendre as L
    u, w = L.leggauss(400)
    norm = np.sum(w * (1 + xi * u**2) ** -2) / 2
    return lambda x: (1 + xi * np.asarray(x) ** 2) ** -2 / norm


def sample_nonrs(rng):
    """Initial angular distributions outside the Romatschke-Strickland family.

    bimodal: mixture of a strongly prolate-in-transverse (xi1 >> 0) and an oblate (xi2 < 0) RS state;
    ring   : energy concentrated on cones |u| ~ u0 (e.g. jets / glasma-like structure).
    Returns (F(u) callable, description)."""
    if rng.random() < 0.5:
        xi1 = float(np.exp(rng.uniform(np.log(3), np.log(30))))
        xi2 = float(rng.uniform(-0.8, -0.3))
        wt = float(rng.uniform(0.2, 0.8))
        f1, f2 = rs_F(xi1), rs_F(xi2)
        return (lambda x: wt * f1(x) + (1 - wt) * f2(x)), dict(kind="bimodal", xi1=xi1, xi2=xi2, w=wt)
    u0 = float(rng.uniform(0.2, 0.9))
    sw = float(rng.uniform(0.08, 0.25))
    return (lambda x: np.exp(-0.5 * ((np.abs(np.asarray(x)) - u0) / sw) ** 2) + 0.05), dict(kind="ring", u0=u0, s=sw)
