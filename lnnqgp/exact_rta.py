"""Exact (integral-equation) solutions of conformal RTA kinetic theory for
Bjorken and Gubser flow, following Florkowski-Ryblewski-Strickland (Bjorken)
and Denicol-Heinz-Martinez-Noronha-Strickland (Gubser).

    eps(t) = D(t,t0) eps_fs(t) + int_{t0}^{t} dt'/tau_R(t') D(t,t') eps(t') K_eps(x(t',t))
    D(t2,t1) = exp(-int_{t1}^{t2} dt/tau_R)

x(t',t) is the momentum-redshift factor between t' and t:
    Bjorken: x = tau'/tau          (one direction, the beam axis, redshifts)
    Gubser : x = cosh rho'/cosh rho (two de Sitter directions redshift)

This is an independent solver used to validate the Legendre hierarchy.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre as npleg

_U, _W = npleg.leggauss(400)
_U = 0.5 * (_U + 1.0)  # map to [0, 1]
_W = 0.5 * _W


def _weights(x, xi, geometry):
    """Energy and special-axis pressure carried by a RS(xi) state after redshift x,
    normalised so that x=1, xi=0 gives (1, 1/3) times the initial energy."""
    x = np.atleast_1d(x)[:, None]
    u = _U[None, :]
    r = (1.0 + xi * u**2) ** -2                         # radial integral factor of RS state
    norm = np.sum(_W * (1.0 + xi * _U**2) ** -2)       # energy at x = 1
    if geometry == "bjorken":
        e = np.sqrt(1 - u**2 + (x * u) ** 2)
        es = (x * u) ** 2 / e
        J = x
    elif geometry == "gubser":
        e = np.sqrt((x**2) * (1 - u**2) + u**2)
        es = u**2 / e
        J = x**2
    else:
        raise ValueError(geometry)
    Ke = (J * e * r) @ _W / norm
    Ks = (J * es * r) @ _W / norm
    return Ke.ravel(), Ks.ravel()


class _Table:
    def __init__(self, geometry, xi=0.0):
        self.lx = np.linspace(np.log(1e-5), np.log(1e5), 6001)
        self.Ke, self.Ks = _weights(np.exp(self.lx), xi, geometry)

    def __call__(self, x):
        lx = np.log(x)
        return np.interp(lx, self.lx, self.Ke), np.interp(lx, self.lx, self.Ks)


def solve_exact(geometry: str, eta_s: float, T0: float, xi0: float,
                s0: float, s1: float, n: int = 2000, tol: float = 1e-11, maxit: int = 500):
    """Returns dict(s, eps, Ps, chi). s = ln tau (Bjorken) or rho (Gubser)."""
    s = np.linspace(s0, s1, n)
    h = s[1] - s[0]
    if geometry == "bjorken":
        a = np.exp(s)
        lnx = s[None, :] - s[:, None]           # x(s'_j, s_i) = tau_j / tau_i
        x = np.exp(np.minimum(lnx, 0.0))
    else:
        a = np.ones_like(s)
        x = np.cosh(s[None, :]) / np.cosh(s[:, None])
    eq = _Table(geometry, 0.0)
    fs = _Table(geometry, xi0)
    tri = np.tril(np.ones((n, n), dtype=bool))
    Ke, Ks = eq(np.where(tri, x, 1.0))
    Ke = np.where(tri, Ke, 0.0)
    Ks = np.where(tri, Ks, 0.0)
    x0 = x[:, 0]
    Ke0, Ks0 = fs(x0)

    eps0 = T0**4
    # initial guess: free streaming
    eps = eps0 * Ke0
    wtrap = np.ones(n) * h
    wtrap[0] = 0.5 * h
    for it in range(maxit):
        tauR = 5.0 * eta_s / eps**0.25
        rate = a / tauR
        cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * h)])
        D = np.exp(-(cum[:, None] - cum[None, :]))          # D(s_i, s_j)
        D = np.where(tri, D, 0.0)
        # trapezoid over j <= i with end-point weight correction
        W = D * Ke * (rate * eps)[None, :] * wtrap[None, :]
        W[np.arange(n), np.arange(n)] *= 0.5
        integral = W.sum(1)
        integral[0] = 0.0
        new = np.exp(-cum) * eps0 * Ke0 + integral
        err = np.max(np.abs(new / eps - 1))
        eps = new
        if err < tol:
            break
    tauR = 5.0 * eta_s / eps**0.25
    rate = a / tauR
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * h)])
    D = np.where(tri, np.exp(-(cum[:, None] - cum[None, :])), 0.0)
    Wp = D * Ks * (rate * eps)[None, :] * wtrap[None, :]
    Wp[np.arange(n), np.arange(n)] *= 0.5
    Ps = np.exp(-cum) * eps0 * Ks0 + Wp.sum(1)
    Ps[0] = eps0 * Ks0[0]
    chi = 0.75 * (Ps / eps - 1.0 / 3.0)
    return dict(s=s, eps=eps, Ps=Ps, chi=chi, iters=it + 1, err=err)
